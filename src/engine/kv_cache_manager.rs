use crate::config::CacheConfig;

use super::block_pool::BlockHash;
use super::block_pool::BlockTable;
use super::block_pool::StatePage;
use super::coordinator::CacheSpec;
use super::coordinator::Coordinator;
use super::kv_bytes::KVBytes;
use super::model_runner::BatchEntry;
use super::sequence::Sequence;
use crate::error::Result;

pub use super::coordinator::recurrent_state::StateBlocks;

/// The cache as the scheduler sees it, as vLLM v1's `KVCacheManager`: the scheduler never
/// sees bytes, hashes or state pages beyond what it hands over.
pub struct KVCacheManager {
    coordinator: Coordinator,
}

impl KVCacheManager {
    /// `store` says that a connector's store takes the boundary state of finished requests.
    pub fn new(specs: &[CacheSpec], config: &CacheConfig, store: bool) -> Result<(Self, KVBytes)> {
        let (bytes, coordinator) = Coordinator::new(specs, config, store)?;
        Ok((Self { coordinator }, bytes))
    }

    /// Whether a request may start from blocks kept in this cache.
    pub fn caches_prefixes(&self) -> bool {
        self.coordinator.caches_prefixes()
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

    pub fn state_groups(&self) -> usize {
        self.coordinator.state_groups()
    }

    pub fn blocks_per_page_of(&self, groups: usize) -> usize {
        self.coordinator.blocks_per_page_of(groups)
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

    pub(super) fn admit(
        &mut self,
        sequence: &mut Sequence,
        hits: BlockTable,
        external: usize,
    ) -> Option<Vec<StatePage>> {
        self.coordinator.admit(sequence, hits, external)
    }

    pub fn prepare_step(
        &mut self,
        sequence: &mut Sequence,
        count: usize,
    ) -> Option<Vec<StatePage>> {
        self.coordinator.prepare_step(sequence, count)
    }

    #[cfg(test)]
    pub fn cache_blocks(&mut self, table: &[u32], hashes: &[BlockHash], full_blocks: usize) {
        self.coordinator.cache_blocks(table, hashes, full_blocks);
    }

    /// The kept state pages for a block boundary, each held one more sequence.
    pub fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        self.coordinator.find_checkpoint(hash)
    }

    pub fn keep_checkpoint(
        &mut self,
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
        previous: &mut Option<BlockHash>,
    ) {
        self.coordinator
            .keep_checkpoint(hash, step, states, previous);
    }

    /// Keeps the pages a step wrote under the junction's hash, as a shared-prefix checkpoint
    /// the publishing sequence's next boundary does not retire.
    pub fn keep_shared_checkpoint(
        &mut self,
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
    ) {
        self.coordinator.keep_shared_checkpoint(hash, step, states);
    }

    /// How many key/value blocks and how many state boundaries are kept for reuse.
    pub fn num_cached(&self) -> (usize, usize) {
        self.coordinator.num_cached()
    }

    /// Returns `false` when the pool is short.
    pub fn allocate_slots(
        &mut self,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        self.coordinator
            .allocate_slots(table, num_computed_tokens, num_new_tokens)
    }

    pub fn has_slots_for(
        &self,
        table_len: usize,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        self.coordinator
            .has_slots_for(table_len, num_computed_tokens, num_new_tokens)
    }

    pub fn free(&mut self, table: &[u32]) {
        self.coordinator.free(table);
    }

    /// How many blocks are free, including cached ones that can be reused.
    pub fn num_free_blocks(&self) -> usize {
        self.coordinator.num_free_blocks()
    }

    /// Hands out the two live state pages of every group; the returned pages are fresh and
    /// the runner zeroes them.
    pub fn allocate_states(&mut self, states: &mut [StateBlocks]) -> Option<Vec<StatePage>> {
        self.coordinator.allocate_states(states)
    }

    /// Swaps a kept state page for a fresh one before it would be written; the runner zeroes
    /// the returned pages.
    pub fn ensure_writable(
        &mut self,
        states: &mut [StateBlocks],
        step: usize,
    ) -> Option<Vec<StatePage>> {
        self.coordinator.ensure_writable(states, step)
    }

    pub fn free_state(&mut self, states: &mut [StateBlocks]) {
        self.coordinator.free_state(states);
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

    pub fn free_order(&self) -> Vec<u32> {
        self.coordinator.free_order()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::block_pool::hash_block_tokens;
    use crate::kernels::CacheFormat;
    use crate::sampling::Rng;
    use crate::sampling::SamplingParams;

    /// Two attention layers of one key/value head of size 2: a block of 64 bytes holds four
    /// tokens of key/value rows, and one state layer's slice of a block is 64 bytes.
    fn config(num_blocks: usize) -> CacheConfig {
        CacheConfig {
            bytes_per_block: 64,
            block_size: 4,
            kv_cache_dtype: CacheFormat::F16,
            num_blocks,
            enable_prefix_caching: false,
            enable_mamba_shared_prefix_checkpoint: false,
        }
    }

    fn caching(num_blocks: usize) -> CacheConfig {
        CacheConfig {
            enable_prefix_caching: true,
            ..config(num_blocks)
        }
    }

    fn shared(num_blocks: usize) -> CacheConfig {
        CacheConfig {
            enable_mamba_shared_prefix_checkpoint: true,
            ..caching(num_blocks)
        }
    }

    fn kv() -> CacheSpec {
        CacheSpec::FullAttention {
            layers: 2,
            kv_heads: 1,
            head_dim: 2,
        }
    }

    /// One delta layer with 12 bytes of state, which fits a block.
    fn small_state() -> CacheSpec {
        CacheSpec::RecurrentState {
            layers: 1,
            bytes_per_sequence: 12,
        }
    }

    /// One delta layer with 100 bytes of state: a page spans two blocks.
    fn state() -> CacheSpec {
        CacheSpec::RecurrentState {
            layers: 1,
            bytes_per_sequence: 100,
        }
    }

    #[test]
    fn grows_a_table_with_the_sequence() {
        let (mut manager, mut bytes) =
            KVCacheManager::new(&[kv(), state()], &config(8), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_slots(&mut table, 0, 3));
        assert_eq!(table, [0]);
        assert!(manager.allocate_slots(&mut table, 3, 2));
        assert_eq!(table, [0, 1]);
        let mut store = bytes.store();
        assert_eq!(store.layout().block_bytes(), 16);
        assert_eq!(store.layout().pages_per_block, 2);
        let (k, v) = store.kv(1);
        assert_eq!(k.len(), 64 * 8 / 2 - 16);
        assert_eq!(v.len(), 64 * 8 / 2 - 16);
        assert_eq!(manager.block_size(), 4);
    }

    #[test]
    fn refuses_a_sequence_beyond_the_pool() {
        let (mut manager, _bytes) = KVCacheManager::new(&[kv()], &config(2), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_slots(&mut table, 0, 8));
        assert_eq!(table.len(), 2);
        assert!(!manager.allocate_slots(&mut table, 8, 1));
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn hands_out_freed_blocks_in_the_order_they_were_released() {
        let (mut manager, _bytes) = KVCacheManager::new(&[kv()], &config(3), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_slots(&mut table, 0, 12));
        assert_eq!(table, [0, 1, 2]);
        manager.free(&[1]);
        manager.free(&[0]);
        assert_eq!(manager.free_order(), vec![1, 0]);
        let mut again = BlockTable::new();
        assert!(manager.allocate_slots(&mut again, 0, 4));
        assert_eq!(again, [1]);
        let mut next = BlockTable::new();
        assert!(manager.allocate_slots(&mut next, 0, 4));
        assert_eq!(next, [0]);
        assert_eq!(manager.num_free_blocks(), 0);
        manager.free(&[2]);
        manager.free(&next);
        assert_eq!(manager.free_order(), vec![2, 0]);
    }

    #[test]
    fn hands_out_zeroed_state_pages_in_pairs_and_swaps_them() {
        let (mut manager, mut bytes) =
            KVCacheManager::new(&[kv(), state()], &config(4), false).unwrap();
        let mut states = vec![StateBlocks::default()];
        assert_eq!(states[0].pair(0), None);
        manager.allocate_states(&mut states).unwrap();
        assert_eq!(states[0].pair(0).map(|(r, _)| r.len()), Some(2));
        let (read, write) = {
            let (read, write) = states[0].pair(0).unwrap();
            (read.to_vec(), write.to_vec())
        };
        let (read, write) = (read.as_slice(), write.as_slice());
        {
            let mut store = bytes.store();
            let (previous, block) = store.state_pair(0, 0, read, write);
            assert!(previous.iter().all(|part| part.iter().all(|&v| v == 0.0)));
            assert_eq!(
                block.iter().map(|part| part.len()).collect::<Vec<_>>(),
                [8, 8, 8, 1]
            );
        }
        bytes.store().state_pair(0, 0, read, write).1[0].fill(1.0);
        {
            let mut store = bytes.store();
            let (previous, block) = store.state_pair(0, 0, read, write);
            assert!(previous.iter().all(|part| part.iter().all(|&v| v == 0.0)));
            assert!(block[0].iter().all(|&v| v == 1.0));
            assert!(block[1].iter().all(|&v| v == 0.0));
        }
        let (next_read, next_write) = states[0].pair(1).unwrap();
        assert_eq!((next_read, next_write), (write, read));
        manager.free_state(&mut states);
        assert_eq!(states[0].pair(0), None);
        // A page handed out again is fresh, and the runner zeroes it.
        let fresh = manager.allocate_states(&mut states).unwrap();
        bytes.zero_state_pages(&fresh);
        let (read, write) = states[0].pair(0).unwrap();
        let mut store = bytes.store();
        for (a, b) in [(read, write), (write, read)] {
            let (first, second) = store.state_pair(0, 0, a, b);
            for part in first.iter().chain(second.iter()) {
                assert!(part.iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn a_state_page_spans_blocks_that_need_not_be_adjacent() {
        // Three of four blocks go to one state page and the key/value table; the page's
        // second block is wherever the pool has a free block.
        let (mut manager, _bytes) =
            KVCacheManager::new(&[kv(), state()], &config(5), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_slots(&mut table, 0, 4));
        assert_eq!(table, [0]);
        let mut states = vec![StateBlocks::default()];
        manager.allocate_states(&mut states).unwrap();
        let (read, write) = states[0].pair(0).unwrap();
        assert_eq!((read.len(), write.len()), (2, 2));
        assert_eq!(read, &[1, 2]);
        assert_eq!(write, &[3, 4]);
        assert_eq!(manager.num_free_blocks(), 0);
    }

    #[test]
    fn every_group_draws_from_the_one_pool() {
        let (mut manager, _bytes) =
            KVCacheManager::new(&[kv(), small_state()], &config(3), false).unwrap();
        manager
            .allocate_states(&mut [StateBlocks::default()])
            .unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_slots(&mut table, 0, 4));
        assert_eq!(manager.num_free_blocks(), 0);
        assert!(!manager.allocate_slots(&mut table, 8, 1));
        assert!(
            manager
                .allocate_states(&mut [StateBlocks::default()])
                .is_none()
        );
    }

    #[test]
    fn a_page_that_cannot_be_finished_gives_its_blocks_back() {
        let (mut manager, _bytes) =
            KVCacheManager::new(&[kv(), state()], &config(3), false).unwrap();
        let mut states = vec![StateBlocks::default()];
        assert!(manager.allocate_states(&mut states).is_none());
        assert_eq!(states[0].pair(0), None);
        assert_eq!(manager.num_free_blocks(), 3);
    }

    #[test]
    fn a_step_is_refused_before_anything_changes_when_the_pool_is_short() {
        // The prompt takes the whole pool, so the next key/value block cannot be had; the
        // kept boundary state it could swap out is the block the step still writes.
        for (num_blocks, admitted) in [(4, false), (5, true)] {
            let (mut cache, _) =
                KVCacheManager::new(&[kv(), small_state()], &caching(num_blocks), false).unwrap();
            let mut seq = Sequence::new(1, vec![7; 8], SamplingParams::default(), Rng::new(0));
            seq.set_block_size(4);
            cache.admit(&mut seq, Vec::new(), 0).unwrap();
            assert_eq!(cache.num_free_blocks(), num_blocks - 4);
            // The prompt's first half ran and kept the state of its boundary; the second
            // half then reads, as `Batch::prepare` advances the step counter.
            cache.prepare_step(&mut seq, 4).unwrap();
            seq.num_computed_tokens = 4;
            seq.steps = 1;
            cache.keep_checkpoint(seq.block_hashes()[0], 0, &mut seq.state, &mut None);
            cache.prepare_step(&mut seq, 4).unwrap();
            seq.num_computed_tokens = 8;
            seq.steps = 2;
            seq.push(7);
            let step = cache.prepare_step(&mut seq, 1);
            assert_eq!(step.is_some(), admitted);
            if admitted {
                // The kept state was reclaimed rather than swapped, and its block pays for
                // the key/value row.
                assert_eq!(seq.blocks.len(), 3);
                assert!(cache.find_checkpoint(seq.block_hashes()[0]).is_none());
            } else {
                assert_eq!(seq.blocks.len(), 2);
                assert_eq!(seq.num_computed_tokens, 8);
                assert_eq!(cache.num_free_blocks(), 0);
                assert_eq!(cache.num_cached(), (0, 1));
            }
        }
    }

    #[test]
    fn a_kept_checkpoint_pays_for_another_sequence_prompt() {
        let (mut cache, _) =
            KVCacheManager::new(&[kv(), small_state()], &caching(5), false).unwrap();
        let mut first = Sequence::new(1, vec![7; 4], SamplingParams::default(), Rng::new(0));
        first.set_block_size(4);
        cache.admit(&mut first, Vec::new(), 0).unwrap();
        cache.keep_checkpoint(first.block_hashes()[0], 0, &mut first.state, &mut None);
        // The read page returns; the kept one stays held by the cache.
        cache.free_state(&mut first.state);
        assert_eq!(cache.num_free_blocks(), 3);
        let mut second = Sequence::new(2, vec![5; 8], SamplingParams::default(), Rng::new(0));
        second.set_block_size(4);
        cache.admit(&mut second, Vec::new(), 0).unwrap();
        assert!(cache.find_checkpoint(first.block_hashes()[0]).is_none());
        assert_eq!(cache.num_cached(), (0, 0));
        assert_eq!(cache.num_free_blocks(), 0);
    }

    #[test]
    fn a_hash_depends_on_the_whole_prefix() {
        let a = hash_block_tokens(0, &[1, 2, 3, 4]);
        assert_eq!(a, hash_block_tokens(0, &[1, 2, 3, 4]));
        assert_ne!(a, hash_block_tokens(0, &[1, 2, 3, 5]));
        assert_ne!(a, hash_block_tokens(0, &[4, 3, 2, 1]));
        assert_ne!(a, hash_block_tokens(7, &[1, 2, 3, 4]));
    }

    #[test]
    fn finds_a_cached_prefix_and_reuses_its_blocks() {
        let (mut cache, _) = KVCacheManager::new(&[kv()], &caching(3), false).unwrap();
        let mut first = Sequence::new(
            1,
            vec![1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            SamplingParams::default(),
            Rng::new(0),
        );
        first.set_block_size(4);
        let mut table = BlockTable::new();
        assert!(cache.allocate_slots(&mut table, 0, 12));
        cache.cache_blocks(&table, first.block_hashes(), 3);
        cache.free(&table);
        assert_eq!(cache.num_free_blocks(), 3);
        assert_eq!(cache.num_cached(), (3, 0));

        // The probe finds the two blocks a shared prefix reuses without holding them;
        // admission takes those and one more block for the rest of the prompt.
        let mut second = Sequence::new(
            2,
            vec![1, 1, 1, 1, 2, 2, 2, 2, 9, 9, 9, 9],
            SamplingParams::default(),
            Rng::new(0),
        );
        second.set_block_size(4);
        let (hits, tokens, junction) = cache.get_computed_blocks(&second);
        assert_eq!(hits, vec![0, 1]);
        assert_eq!(tokens, 8);
        assert_eq!(junction, 0);
        assert_eq!(cache.num_free_blocks(), 3);
        cache.admit(&mut second, hits, 0).unwrap();
        assert_eq!(second.blocks, [0, 1, 2]);
        assert_eq!(
            (second.num_computed_tokens, second.num_cached_tokens),
            (8, 8)
        );
        assert_eq!(cache.num_free_blocks(), 0);
        cache.free_sequence(&mut second);
        assert_eq!(cache.num_free_blocks(), 3);

        // A new block takes the tail block first, because every reusable prefix depends on
        // the earliest blocks, and forgets only that block's hash.
        let mut fresh = BlockTable::new();
        assert!(cache.allocate_slots(&mut fresh, 0, 4));
        assert_eq!(fresh, [2]);
        assert_eq!(cache.num_cached(), (2, 0));
        assert_eq!(cache.get_computed_blocks(&first), (vec![0, 1], 8, 0));
    }

    #[test]
    fn keeps_the_state_at_a_boundary_until_it_is_replaced_or_evicted() {
        let (mut manager, _bytes) =
            KVCacheManager::new(&[kv(), state()], &caching(5), false).unwrap();
        let mut states = vec![StateBlocks::default()];
        manager.allocate_states(&mut states).unwrap();
        assert_eq!(manager.num_free_blocks(), 1);
        let mut previous = None;
        manager.keep_checkpoint(11, 0, &mut states, &mut previous);
        assert_eq!(previous, Some(11));
        assert_eq!(manager.num_cached(), (0, 1));
        // The sequence gives up its pages; the kept ones stay held by the cache.
        manager.free_state(&mut states);
        assert_eq!(manager.num_free_blocks(), 3);
        let kept = manager.find_checkpoint(11).expect("the boundary is kept");
        assert_eq!(kept.len(), 1);
        // Finding it holds it for one more sequence; that hold goes back here.
        manager.free(&kept[0]);
        assert!(manager.find_checkpoint(12).is_none());

        // Three blocks are free; two more state pages need four, so the boundary is evicted.
        let mut more = vec![StateBlocks::default()];
        manager.allocate_states(&mut more).unwrap();
        assert_eq!(manager.num_free_blocks(), 1);
        assert!(manager.find_checkpoint(11).is_none());
        assert_eq!(manager.num_cached(), (0, 0));
        manager.free_state(&mut more);
        assert_eq!(manager.num_free_blocks(), 5);
    }

    #[test]
    fn a_replaced_checkpoint_can_only_be_retired_by_its_publisher() {
        let (mut cache, _) = KVCacheManager::new(&[kv(), state()], &caching(8), false).unwrap();
        let mut a = [StateBlocks::default()];
        let mut b = [StateBlocks::default()];
        cache.allocate_states(&mut a).unwrap();
        cache.allocate_states(&mut b).unwrap();
        let (mut old, mut new) = (None, None);
        cache.keep_checkpoint(11, 0, &mut a, &mut old);
        cache.keep_checkpoint(11, 0, &mut b, &mut new);
        cache.keep_checkpoint(22, 1, &mut a, &mut old);
        assert_eq!(cache.num_cached(), (0, 2));
        cache.free_state(&mut a);
        cache.free_state(&mut b);
        assert_eq!(cache.num_free_blocks(), 4);
        let mut table = Vec::new();
        assert!(cache.allocate_slots(&mut table, 0, 32));
        cache.free(&table);
        assert_eq!(cache.num_free_blocks(), 8);
        assert_eq!(cache.num_cached(), (0, 0));
    }

    #[test]
    fn a_shared_checkpoint_survives_its_sequences_next_boundary_and_leaves_under_pressure() {
        assert!(
            !KVCacheManager::new(&[kv(), state()], &caching(8), false)
                .unwrap()
                .0
                .shared_prefix_checkpoint()
        );
        let (mut cache, _) = KVCacheManager::new(&[kv(), state()], &shared(8), false).unwrap();
        assert!(cache.shared_prefix_checkpoint());
        let mut states = [StateBlocks::default()];
        cache.allocate_states(&mut states).unwrap();
        let mut previous = None;
        cache.keep_checkpoint(11, 0, &mut states, &mut previous);
        cache.keep_shared_checkpoint(22, 1, &mut states);
        // The shared keep leaves the sequence's replaceable checkpoint as it was.
        assert_eq!(previous, Some(11));
        cache.keep_checkpoint(33, 2, &mut states, &mut previous);
        assert_eq!(previous, Some(33));
        assert!(cache.find_checkpoint(11).is_none());
        let kept = cache.find_checkpoint(22).expect("the junction is kept");
        cache.free(&kept[0]);
        cache.free_state(&mut states);

        // New state pages press the pool; the shared checkpoint leaves like any other,
        // least recently used first.
        let mut more = [StateBlocks::default()];
        cache.allocate_states(&mut more).unwrap();
        assert_eq!(cache.num_free_blocks(), 0);
        assert_eq!(cache.num_cached(), (0, 2));
        let mut last = [StateBlocks::default()];
        cache.allocate_states(&mut last).unwrap();
        assert!(cache.find_checkpoint(22).is_none());
        assert!(cache.find_checkpoint(33).is_none());
    }

    #[test]
    fn a_failed_admission_never_acquires_the_shorter_joint_hit() {
        let (mut cache, _) =
            KVCacheManager::new(&[kv(), small_state()], &caching(5), true).unwrap();
        let mut seq = Sequence::new(1, vec![1; 9], SamplingParams::default(), Rng::new(0));
        seq.set_block_size(4);
        let mut table = Vec::new();
        assert!(cache.allocate_slots(&mut table, 0, 8));
        cache.cache_blocks(&table, seq.block_hashes(), 2);
        let mut state = [StateBlocks::default()];
        cache.allocate_states(&mut state).unwrap();
        cache.keep_checkpoint(seq.block_hashes()[0], 0, &mut state, &mut None);
        cache.free(&table);
        let order = cache.free_order();
        for _ in 0..100 {
            let (hits, tokens, _) = cache.get_computed_blocks(&seq);
            assert_eq!((hits.len(), tokens), (1, 4));
            assert!(cache.admit(&mut seq, hits, 0).is_none());
            assert_eq!(cache.free_order(), order);
            assert!(seq.blocks.is_empty() && seq.state.is_empty());
            assert_eq!((seq.num_computed_tokens, seq.num_cached_tokens), (0, 0));
        }
        cache.free_state(&mut state);
        let (hits, _, _) = cache.get_computed_blocks(&seq);
        cache.admit(&mut seq, hits, 4).unwrap();
        let previous = cache.find_checkpoint(seq.block_hashes()[0]);
        assert!(previous.is_none());
        assert_eq!(seq.num_cached_tokens, 8);
        cache.free_sequence(&mut seq);
        assert_eq!(cache.num_free_blocks(), 5);
        assert_eq!(cache.get_computed_blocks(&seq).1, 0);
    }

    #[test]
    fn unequal_state_fragment_counts_are_rejected() {
        assert!(KVCacheManager::new(&[kv(), state(), small_state()], &caching(8), false).is_err());
    }
}
