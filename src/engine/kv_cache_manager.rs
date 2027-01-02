use super::block_pool::BlockHash;
use super::block_pool::BlockTable;
use super::block_pool::StatePage;
use super::kv_bytes::KVBytes;
use super::kv_cache_coordinator::CacheSpec;
use super::kv_cache_coordinator::KVCacheCoordinator;
use super::kv_connector::BlockRef;
use super::sequence::Sequence;
use crate::config::CacheConfig;
use crate::error::Result;
use std::collections::HashMap;
use std::ops::Range;

struct PendingSave {
    index: usize,
    pages: Vec<StatePage>,
}

/// The cache as the scheduler sees it, as vLLM v1's `KVCacheManager`.
pub struct KVCacheManager {
    coordinator: KVCacheCoordinator,
    saves: HashMap<u64, PendingSave>,
}

impl KVCacheManager {
    /// `store` says that a connector's store takes the boundary state of finished requests.
    pub fn new(specs: &[CacheSpec], config: &CacheConfig, store: bool) -> Result<(Self, KVBytes)> {
        let (bytes, coordinator) = KVCacheCoordinator::new(specs, config, store)?;
        Ok((
            Self {
                coordinator,
                saves: HashMap::new(),
            },
            bytes,
        ))
    }

    /// Whether the state at a block boundary is kept, for this cache or for a store.
    pub fn keeps_boundary_state(&self) -> bool {
        self.coordinator.keeps_boundary_state()
    }

    /// Whether the state at a shared-prefix junction is kept, as vLLM's
    /// `enable_mamba_shared_prefix_checkpoint`: true only when the setting is on and the
    /// local prefix cache is on.
    pub fn shared_prefix_checkpoint(&self) -> bool {
        self.coordinator.shared_prefix_checkpoint()
    }

    pub(super) fn prefill_checkpoint(&self, sequence: &Sequence) -> Option<usize> {
        self.coordinator.prefill_checkpoint(sequence)
    }

    pub fn num_state_groups(&self) -> usize {
        self.coordinator.num_state_groups()
    }

    /// Blocks one state page spans, the same for every group.
    pub fn blocks_per_page(&self) -> usize {
        self.coordinator.blocks_per_page()
    }

    pub fn block_size(&self) -> usize {
        self.coordinator.block_size()
    }

    /// Probes a joint KV and recurrent prefix. References are acquired only on admission.
    /// The third value is the shared-prefix junction, whole blocks of key/value cache found
    /// beyond what the request can resume from.
    pub fn get_computed_blocks(&self, sequence: &Sequence) -> (BlockTable, usize, usize) {
        self.coordinator.get_computed_blocks(sequence)
    }

    /// Reserves the whole prompt and all borrowed blocks together. On failure the
    /// sequence and the pool are unchanged.
    pub(super) fn admit(
        &mut self,
        sequence: &mut Sequence,
        hits: BlockTable,
        external: usize,
    ) -> bool {
        self.coordinator.admit(sequence, hits, external)
    }

    /// Reserves all groups for the step. Returns false when the pool is short.
    pub fn prepare_step(&mut self, sequence: &mut Sequence, count: usize) -> bool {
        self.coordinator.prepare_step(sequence, count)
    }

    /// Drains the pages the runner must clear before loading or computing this batch,
    /// like vLLM's `take_new_block_ids`. Borrowed pages never enter this list.
    pub fn take_zero_pages(&mut self) -> Vec<StatePage> {
        self.coordinator.take_zero_pages()
    }

    /// Only the external suffix and its private read pages are load destinations.
    pub(super) fn blocks_for_load(&self, sequence: &Sequence, local: usize) -> Vec<BlockRef> {
        let (kv, hashes) = self.full_blocks(sequence, local);
        let pages = sequence.state.iter().map(|state| {
            state
                .pair(0)
                .expect("an admitted sequence holds state pages")
                .0
        });
        BlockRef::from_groups(kv, hashes, pages)
    }

    /// Pin the last full boundary, including a shared junction. Its pages may already
    /// have left the sequence's live slots. The sequence itself holds the KV blocks.
    pub(super) fn reserve_save(&mut self, index: usize, sequence: &Sequence) -> Vec<BlockRef> {
        debug_assert!(!self.held_for_save(sequence.request_id));
        let (kv, hashes) = self.full_blocks(sequence, 0);
        let pages = hashes
            .last()
            .and_then(|&hash| self.find_checkpoint(hash))
            .unwrap_or_default();
        let blocks = BlockRef::from_groups(kv, hashes, pages.iter().map(Vec::as_slice));
        self.saves
            .insert(sequence.request_id, PendingSave { index, pages });
        blocks
    }

    pub(super) fn held_for_save(&self, request_id: u64) -> bool {
        self.saves.contains_key(&request_id)
    }

    /// The checkpoint has a separate hold. Once the last forward drains,
    /// neither live state page nor the partial KV tail is a transfer source.
    pub(super) fn keep_save_sources(&mut self, sequence: &mut Sequence) {
        let keep = sequence.num_computed_tokens / self.block_size();
        self.coordinator.release_except_prefix(sequence, keep);
    }

    /// A declined or acknowledged save drops the extra holds exactly once.
    pub(super) fn release_save(&mut self, request_id: u64) -> Option<usize> {
        let save = self.saves.remove(&request_id)?;
        for page in save.pages {
            self.free(&page);
        }
        Some(save.index)
    }

    /// Full blocks only, as in vLLM's `get_block_ids_for_computed_tokens`. The table
    /// can extend past them for the rest of the prompt or a step scheduled ahead.
    fn full_blocks<'a>(
        &self,
        sequence: &'a Sequence,
        start: usize,
    ) -> (&'a [u32], &'a [BlockHash]) {
        let range = start / self.block_size()..sequence.num_computed_tokens / self.block_size();
        (
            &sequence.blocks[range.clone()],
            &sequence.block_hashes[range],
        )
    }

    /// The kept state pages for a block boundary, each held one more sequence.
    pub fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        self.coordinator.find_checkpoint(hash)
    }

    /// How many key/value blocks and how many state boundaries are kept for reuse.
    pub fn num_cached(&self) -> (usize, usize) {
        self.coordinator.num_cached()
    }

    /// Blocks in use over all blocks, as vLLM's `KVCacheManager.usage`: only what live
    /// requests hold; blocks only checkpoints hold count as free, as vLLM's cached blocks do.
    pub fn usage(&self) -> f64 {
        self.coordinator.usage()
    }

    /// Releases blocks by id: a key/value table, or the kept pages a request borrowed.
    pub fn free(&mut self, blocks: &[u32]) {
        self.coordinator.release_blocks(blocks);
    }

    /// Releases everything a sequence holds, so it starts over when it is scheduled again.
    pub fn free_sequence(&mut self, sequence: &mut Sequence) {
        debug_assert!(!self.held_for_save(sequence.request_id));
        self.coordinator.free_sequence(sequence);
    }

    /// Publish the confirmed token range and the state at its last boundary.
    pub(super) fn cache_blocks(
        &mut self,
        sequence: &mut Sequence,
        computed: Range<usize>,
        completed_steps: usize,
    ) {
        self.coordinator
            .cache_blocks(sequence, computed, completed_steps);
    }
}
