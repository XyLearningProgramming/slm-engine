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

/// The cache as the scheduler sees it, as vLLM v1's `KVCacheManager`: a layout-free interface
/// over the coordinator, which owns the block pool and one manager per kind of cache group.
/// The scheduler never sees bytes, hashes or state pages beyond what it hands over.
pub struct KVCacheManager {
    coordinator: Coordinator,
}

impl KVCacheManager {
    /// Builds the cache over a pool of `config.num_blocks` blocks, and the cache bytes the
    /// model runner keeps.
    pub fn new(specs: &[CacheSpec], config: &CacheConfig) -> Result<(Self, KVBytes)> {
        let (bytes, coordinator) = Coordinator::new(specs, config)?;
        Ok((Self { coordinator }, bytes))
    }

    /// Whether full key/value blocks and the state at block boundaries are kept for reuse.
    pub fn enable_prefix_caching(&self) -> bool {
        self.coordinator.enable_prefix_caching()
    }

    /// The number of state groups, one per `RecurrentState` spec.
    pub fn state_groups(&self) -> usize {
        self.coordinator.state_groups()
    }

    /// The page size when there are `groups` state groups, zero when there are none.
    pub fn blocks_per_page_of(&self, groups: usize) -> usize {
        self.coordinator.blocks_per_page_of(groups)
    }

    /// Tokens of key/value rows in one block.
    pub fn block_size(&self) -> usize {
        self.coordinator.block_size()
    }

    /// The longest run of a prefix's block hashes that the cache still holds, touching each
    /// block so it stays.
    pub fn find_cache_hits(&mut self, hashes: &[BlockHash]) -> Vec<u32> {
        self.coordinator.find_cache_hits(hashes)
    }

    /// Restores what the cache holds for a sequence's prefix and returns the fresh state pages
    /// handed out beside it, which the runner zeroes; the sequence then starts with that many
    /// tokens read.
    pub fn get_computed_blocks(&mut self, sequence: &mut Sequence) -> Vec<StatePage> {
        self.coordinator.get_computed_blocks(sequence)
    }

    /// Keeps the full blocks of a sequence's key/value table reusable under their hashes.
    pub fn cache_blocks(&mut self, table: &[u32], hashes: &[BlockHash], full_blocks: usize) {
        self.coordinator.cache_blocks(table, hashes, full_blocks);
    }

    /// The kept state pages for a block boundary, held by one more sequence.
    pub fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        self.coordinator.find_checkpoint(hash)
    }

    /// Keeps the state pages a sequence wrote this step for the block boundary named by
    /// `hash`, replacing the boundary the sequence kept before.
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

    /// How many key/value blocks and how many state boundaries are kept for reuse.
    pub fn num_cached(&self) -> (usize, usize) {
        self.coordinator.num_cached()
    }

    /// Grows a sequence's key/value table until it holds `num_computed_tokens + num_new_tokens`
    /// tokens; `false` when the pool is short.
    pub fn allocate_slots(
        &mut self,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        self.coordinator
            .allocate_slots(table, num_computed_tokens, num_new_tokens)
    }

    /// Whether the pool could hold `tokens` more tokens for a sequence that has read
    /// `num_computed_tokens` so far, over the `table_len` blocks it already holds.
    pub fn has_slots_for(
        &self,
        table_len: usize,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        self.coordinator
            .has_slots_for(table_len, num_computed_tokens, num_new_tokens)
    }

    /// Releases the blocks of a key/value table.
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

    /// Releases the live state pages of every group.
    pub fn free_state(&mut self, states: &mut [StateBlocks]) {
        self.coordinator.free_state(states);
    }

    /// Releases everything a sequence holds, so it starts over when it is scheduled again.
    pub fn free_sequence(&mut self, sequence: &mut Sequence) {
        self.coordinator.free_sequence(sequence);
    }

    /// Sets whether a finished step keeps the state it wrote at a block boundary for a
    /// connector to store, where the local cache does not reuse prefixes.
    pub fn set_keep_state(&mut self, keep: bool) {
        self.coordinator.set_keep_state(keep);
    }

    /// Books a batch that came back: each of its entries has run its step, so its tokens are
    /// computed, and with prefix caching its full key/value blocks are kept and, where its
    /// step ended at a block boundary, the state it wrote. An entry in `dropped` did not run.
    /// Returns the sequences that finished earlier and now hold no step in flight, so their
    /// blocks are released here.
    pub fn complete(
        &mut self,
        sequences: &mut [Sequence],
        entries: &[BatchEntry],
        dropped: &[usize],
    ) -> Vec<usize> {
        self.coordinator.complete(sequences, entries, dropped)
    }

    /// The free blocks in the order they are handed out next.
    pub fn free_order(&self) -> Vec<u32> {
        self.coordinator.free_order()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::block_pool::hash_block_tokens;
    use crate::kernels::CacheFormat;

    /// Two attention layers of one key/value head of size 2: a block of 64 bytes holds four
    /// tokens of key/value rows, and one state layer's slice of a block is 64 bytes.
    fn config(num_blocks: usize) -> CacheConfig {
        CacheConfig {
            bytes_per_block: 64,
            block_size: 4,
            kv_cache_dtype: CacheFormat::F16,
            num_blocks,
            enable_prefix_caching: false,
        }
    }

    fn caching(num_blocks: usize) -> CacheConfig {
        CacheConfig {
            enable_prefix_caching: true,
            ..config(num_blocks)
        }
    }

    fn hashes(blocks: &[[u32; 4]]) -> Vec<BlockHash> {
        let mut parent = 0;
        blocks
            .iter()
            .map(|block| {
                parent = hash_block_tokens(parent, block);
                parent
            })
            .collect()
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
        let (mut manager, mut bytes) = KVCacheManager::new(&[kv(), state()], &config(8)).unwrap();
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
        let (mut manager, _bytes) = KVCacheManager::new(&[kv()], &config(2)).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_slots(&mut table, 0, 8));
        assert_eq!(table.len(), 2);
        assert!(!manager.allocate_slots(&mut table, 8, 1));
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn hands_out_freed_blocks_in_the_order_they_were_released() {
        let (mut manager, _bytes) = KVCacheManager::new(&[kv()], &config(3)).unwrap();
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
        let (mut manager, mut bytes) = KVCacheManager::new(&[kv(), state()], &config(4)).unwrap();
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
        let (mut manager, _bytes) = KVCacheManager::new(&[kv(), state()], &config(5)).unwrap();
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
            KVCacheManager::new(&[kv(), small_state()], &config(3)).unwrap();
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
        let (mut manager, _bytes) = KVCacheManager::new(&[kv(), state()], &config(3)).unwrap();
        let mut states = vec![StateBlocks::default()];
        assert!(manager.allocate_states(&mut states).is_none());
        assert_eq!(states[0].pair(0), None);
        assert_eq!(manager.num_free_blocks(), 3);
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
        let blocks = [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]];
        let keys = hashes(&blocks);
        let (mut manager, _bytes) = KVCacheManager::new(&[kv()], &caching(3)).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_slots(&mut table, 0, 12));
        manager.cache_blocks(&table, &keys, 3);
        manager.free(&table);
        assert_eq!(manager.num_free_blocks(), 3);
        assert_eq!(manager.num_cached(), (3, 0));

        // The first two blocks of a prefix that shares them are found and held again, and a
        // prefix that shares nothing is not found at all.
        let next = hashes(&[blocks[0], blocks[1], [9, 9, 9, 9]]);
        assert_eq!(manager.find_cache_hits(&next), [0, 1]);
        assert_eq!(manager.num_free_blocks(), 1);
        assert_eq!(manager.find_cache_hits(&keys), [0, 1, 2]);
        assert!(manager.find_cache_hits(&hashes(&[[7, 7, 7, 7]])).is_empty());
        // Every hold of the three blocks goes back.
        manager.free(&[0, 0, 1, 1, 2]);
        assert_eq!(manager.num_free_blocks(), 3);

        // A new block takes the least recently released one and forgets its hash: the prefix
        // is then found only from its second block on, which is no longer a prefix hit.
        let mut fresh = BlockTable::new();
        assert!(manager.allocate_slots(&mut fresh, 0, 4));
        assert_eq!(fresh, [0]);
        assert_eq!(manager.num_cached(), (2, 0));
        assert!(manager.find_cache_hits(&keys).is_empty());
    }

    #[test]
    fn keeps_the_state_at_a_boundary_until_it_is_replaced_or_evicted() {
        let (mut manager, _bytes) = KVCacheManager::new(&[kv(), state()], &caching(5)).unwrap();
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
}
