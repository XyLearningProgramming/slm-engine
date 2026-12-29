use crate::config::CacheConfig;
use crate::engine::model_runner::BatchEntry;
use crate::engine::sequence::Sequence;
use crate::error::Error;
use crate::error::Result;
use crate::kernels::KvLayout;
use std::mem::size_of;

use super::block_pool::BlockHash;
use super::block_pool::BlockPool;
use super::block_pool::BlockTable;
use super::block_pool::StatePage;
use super::kv_bytes::KVBytes;
use super::kv_bytes::StateGroup;
use super::kv_bytes::state_group;

mod full_attention;
pub(super) mod recurrent_state;

use full_attention::FullAttentionManager;
use recurrent_state::RecurrentStateManager;
use recurrent_state::StateBlocks;

/// Every group's blocks come from the one cache pool, and a block is one key/value page wide,
/// so whatever it holds has that many bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSpec {
    FullAttention {
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
    },
    /// The recurrent state of a group of delta-net layers; a sequence holds two state pages of
    /// `bytes_per_sequence` bytes each per group.
    RecurrentState {
        layers: usize,
        bytes_per_sequence: usize,
    },
}

/// The cache policy over the block pool, as vLLM v1's `KVCacheCoordinator`; the bytes stay
/// with the model runner.
pub(super) struct Coordinator {
    pool: BlockPool,
    layout: KvLayout,
    groups: Vec<StateGroup>,
    attention: FullAttentionManager,
    recurrent: RecurrentStateManager,
    /// Key/value blocks and boundary state are kept for later requests here.
    prefix_caching: bool,
    /// A connector's store takes the boundary state of finished requests.
    store: bool,
}

impl Coordinator {
    pub(super) fn new(
        specs: &[CacheSpec],
        config: &CacheConfig,
        store: bool,
    ) -> Result<(KVBytes, Self)> {
        let mut layout = None;
        let mut groups = Vec::new();
        for spec in specs {
            match *spec {
                CacheSpec::FullAttention {
                    layers,
                    kv_heads,
                    head_dim,
                } => {
                    if layout.is_some() {
                        return Err(Error::Cache(
                            "the model asks for more than one key/value cache".into(),
                        ));
                    }
                    let kv_layout = KvLayout {
                        n_kv_heads: kv_heads,
                        head_dim,
                        block_tokens: config.block_size,
                        pages_per_block: layers,
                        format: config.kv_cache_dtype,
                    };
                    if layers * 2 * kv_layout.block_bytes() != config.bytes_per_block {
                        return Err(Error::Cache(format!(
                            "{} key/value layers of {} bytes do not fill a block of {} bytes",
                            layers,
                            2 * kv_layout.block_bytes(),
                            config.bytes_per_block
                        )));
                    }
                    layout = Some(kv_layout);
                }
                CacheSpec::RecurrentState {
                    layers,
                    bytes_per_sequence,
                } => {
                    if layers == 0 || bytes_per_sequence % size_of::<f32>() != 0 {
                        return Err(Error::Cache(
                            "a recurrent state group needs layers, and a state must be a whole number of 32-bit floats".into(),
                        ));
                    }
                    groups.push(state_group(
                        layers,
                        bytes_per_sequence,
                        config.bytes_per_block,
                    )?);
                }
            }
        }
        let Some(layout) = layout else {
            return Err(Error::Cache(
                "the model has no attention layers, so the size of a cache block is not set".into(),
            ));
        };
        let bytes = KVBytes::new(
            layout,
            config.bytes_per_block,
            groups.clone(),
            config.num_blocks,
        );
        let coordinator = Self {
            pool: BlockPool::new(config.num_blocks),
            layout,
            groups,
            attention: FullAttentionManager::new(config.block_size),
            recurrent: RecurrentStateManager::new(),
            prefix_caching: config.enable_prefix_caching,
            store,
        };
        Ok((bytes, coordinator))
    }

    /// Whether a request may start from blocks kept in this cache.
    pub(super) fn caches_prefixes(&self) -> bool {
        self.prefix_caching
    }

    /// Whether the state at a block boundary is kept, for this cache or for a store.
    pub(super) fn keeps_boundary_state(&self) -> bool {
        self.prefix_caching || self.store
    }

    pub(super) fn state_groups(&self) -> usize {
        self.groups.len()
    }

    pub(super) fn blocks_per_page_of(&self, groups: usize) -> usize {
        groups
            .checked_sub(1)
            .map_or(0, |g| self.groups[g].blocks_per_page)
    }

    pub(super) fn block_size(&self) -> usize {
        self.layout.block_tokens
    }

    pub(super) fn allocate_slots(
        &mut self,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        self.attention
            .allocate_slots(&mut self.pool, table, num_computed_tokens, num_new_tokens)
    }

    pub(super) fn has_slots_for(
        &self,
        table_len: usize,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        self.attention
            .has_slots_for(&self.pool, table_len, num_computed_tokens, num_new_tokens)
    }

    pub(super) fn free(&mut self, table: &[u32]) {
        for &id in table {
            self.pool.release(id as usize);
        }
    }

    pub(super) fn num_free_blocks(&self) -> usize {
        self.pool.num_free()
    }

    pub(super) fn find_cache_hits(&mut self, hashes: &[BlockHash]) -> Vec<u32> {
        self.attention.find_cache_hits(&mut self.pool, hashes)
    }

    pub(super) fn cache_blocks(&mut self, table: &[u32], hashes: &[BlockHash], full_blocks: usize) {
        self.attention
            .cache_blocks(&mut self.pool, table, hashes, full_blocks);
    }

    pub(super) fn allocate_states(&mut self, states: &mut [StateBlocks]) -> Option<Vec<StatePage>> {
        self.recurrent
            .allocate_states(&mut self.pool, &self.groups, states)
    }

    pub(super) fn ensure_writable(
        &mut self,
        states: &mut [StateBlocks],
        step: usize,
    ) -> Option<Vec<StatePage>> {
        self.recurrent
            .ensure_writable(&mut self.pool, &self.groups, states, step)
    }

    pub(super) fn free_state(&mut self, states: &mut [StateBlocks]) {
        RecurrentStateManager::free_state(&mut self.pool, states);
    }

    pub(super) fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        self.recurrent.find_checkpoint(&mut self.pool, hash)
    }

    pub(super) fn keep_checkpoint(
        &mut self,
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
        previous: &mut Option<BlockHash>,
    ) {
        self.recurrent
            .keep_checkpoint(&mut self.pool, hash, step, states, previous);
    }

    pub(super) fn num_cached(&self) -> (usize, usize) {
        (self.pool.num_cached(), self.recurrent.num_checkpoints())
    }

    pub(super) fn free_order(&self) -> Vec<u32> {
        self.pool.free_order()
    }

    /// Books a batch that came back. An entry in `dropped` did not run. Returns the sequences that
    /// finished earlier and now hold no step in flight, so their blocks are released here.
    pub(super) fn complete(
        &mut self,
        sequences: &mut [Sequence],
        entries: &[BatchEntry],
        dropped: &[usize],
    ) -> Vec<usize> {
        let mut released = Vec::new();
        for entry in entries {
            let sequence = &mut sequences[entry.index];
            sequence.in_flight -= 1;
            if !dropped.contains(&entry.index) {
                sequence.num_computed_tokens += entry.count;
                sequence.tokens_ahead -= entry.count;
                sequence.sampling_in_flight -= entry.samples() as usize;
                if self.keeps_boundary_state() {
                    self.keep(sequence, entry.step);
                }
            } else {
                sequence.tokens_ahead -= entry.count;
                sequence.sampling_in_flight -= entry.samples() as usize;
            }
            if sequence.in_flight == 0 && sequence.status.finished() {
                self.free_sequence(sequence);
                released.push(entry.index);
            }
        }
        released
    }

    /// Restores the longest prefix for which the cache holds both the key/value blocks and the
    /// kept state pages of every recurrent group, since the delta layers cannot reuse key/value
    /// blocks without the state there. Returns the fresh state pages handed out beside it.
    pub(super) fn get_computed_blocks(&mut self, sequence: &mut Sequence) -> Vec<StatePage> {
        // The last token is always read again to get its logits, so a hit never covers it.
        let reusable = (sequence.tokens() - 1) / self.block_size();
        let mut hits = self.find_cache_hits(sequence.block_hashes());
        hits.truncate(reusable);
        let boundary = hits
            .len()
            .checked_sub(1)
            .map(|i| sequence.block_hashes()[i]);
        let kept = boundary.and_then(|hash| self.find_checkpoint(hash));
        let (Some(pages), Some(_)) = (kept, boundary) else {
            // No boundary holds both; the key/value blocks that were touched go back.
            self.free(&hits);
            return Vec::new();
        };
        sequence
            .state
            .resize(self.state_groups(), StateBlocks::default());
        let Some(fresh) = self.allocate_states(&mut sequence.state) else {
            self.free_state(&mut sequence.state);
            self.free(&hits);
            self.free(&pages.iter().flatten().copied().collect::<Vec<_>>());
            return Vec::new();
        };
        for (state, page) in sequence.state.iter_mut().zip(&pages) {
            let fresh = state.replace_read(0, page.clone());
            self.free(&fresh);
        }
        sequence.blocks = hits;
        sequence.num_computed_tokens = sequence.blocks.len() * self.block_size();
        sequence.num_cached_tokens = sequence.num_computed_tokens;
        fresh
    }

    fn keep(&mut self, sequence: &mut Sequence, step: usize) {
        let block_size = self.block_size();
        let full_blocks = sequence.num_computed_tokens / block_size;
        if self.caches_prefixes() {
            self.cache_blocks(&sequence.blocks, &sequence.block_hashes, full_blocks);
        }
        if self.keeps_boundary_state() && sequence.num_computed_tokens.is_multiple_of(block_size) {
            let hash = sequence.block_hashes[full_blocks - 1];
            self.keep_checkpoint(hash, step, &mut sequence.state, &mut sequence.checkpoint);
        }
    }

    pub(super) fn free_sequence(&mut self, sequence: &mut Sequence) {
        self.free(&sequence.blocks);
        self.free_state(&mut sequence.state);
        sequence.blocks.clear();
        sequence.num_computed_tokens = 0;
    }
}
