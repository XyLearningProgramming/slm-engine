use crate::config::CacheConfig;

use super::block_pool::BlockHash;
use super::block_pool::BlockTable;
use super::block_pool::StatePage;
use super::kv_bytes::KVBytes;
use super::kv_cache_coordinator::CacheSpec;
use super::kv_cache_coordinator::KVCacheCoordinator;
use super::model_runner::BatchEntry;
use super::sequence::Sequence;
use crate::error::Result;

pub use super::kv_cache_coordinator::recurrent_state::StateBlocks;

/// The cache as the scheduler sees it, as vLLM v1's `KVCacheManager`: the scheduler never
/// sees bytes, hashes or state pages beyond what it hands over.
pub struct KVCacheManager {
    coordinator: KVCacheCoordinator,
}

impl KVCacheManager {
    /// `store` says that a connector's store takes the boundary state of finished requests.
    pub fn new(specs: &[CacheSpec], config: &CacheConfig, store: bool) -> Result<(Self, KVBytes)> {
        let (bytes, coordinator) = KVCacheCoordinator::new(specs, config, store)?;
        Ok((Self { coordinator }, bytes))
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

    /// Reserves the prompt, its two live state pages and all borrowed blocks together;
    /// `None` leaves the sequence untouched.
    pub(super) fn admit(
        &mut self,
        sequence: &mut Sequence,
        hits: BlockTable,
        external: usize,
    ) -> Option<Vec<StatePage>> {
        self.coordinator.admit(sequence, hits, external)
    }

    /// Reserves the step's key/value blocks and state pages; `None` when the pool is short.
    pub fn prepare_step(
        &mut self,
        sequence: &mut Sequence,
        count: usize,
    ) -> Option<Vec<StatePage>> {
        self.coordinator.prepare_step(sequence, count)
    }

    /// The kept state pages for a block boundary, each held one more sequence.
    pub fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        self.coordinator.find_checkpoint(hash)
    }

    /// How many key/value blocks and how many state boundaries are kept for reuse.
    pub fn num_cached(&self) -> (usize, usize) {
        self.coordinator.num_cached()
    }

    /// Releases blocks by id: a key/value table, or the kept pages a request borrowed.
    pub fn free(&mut self, blocks: &[u32]) {
        self.coordinator.free(blocks);
    }

    /// Releases everything a sequence holds, so it starts over when it is scheduled again.
    pub fn free_sequence(&mut self, sequence: &mut Sequence) {
        self.coordinator.free_sequence(sequence);
    }

    /// Books a batch that came back. An entry in `dropped` did not run. Returns the sequences that
    /// finished earlier and now hold no step in flight. The core owns their release.
    pub fn complete(
        &mut self,
        sequences: &mut [Sequence],
        entries: &[BatchEntry],
        dropped: &[usize],
    ) -> Vec<usize> {
        self.coordinator.complete(sequences, entries, dropped)
    }
}
