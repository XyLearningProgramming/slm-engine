use crate::config::CacheConfig;
use crate::engine::sequence::Sequence;
use crate::error::Error;
use crate::error::Result;
use std::ops::Range;

use super::super::block_pool::BlockHash;
use super::super::block_pool::BlockPool;
use super::super::block_pool::BlockTable;
use super::super::block_pool::StatePage;
use super::super::kv_bytes::KVBytes;

use super::full_attention::FullAttentionManager;
use super::recurrent_state::Boundary;
use super::recurrent_state::RecurrentStateManager;
use super::recurrent_state::StateBlocks;
use super::spec::CacheSpec;
use super::spec::cache_layout;

// Minimum useful prefix and allowance for a still unknown private suffix.
const PRIVATE_TAIL: usize = 128;

/// The cache policy over the block pool, as vLLM v1's `KVCacheCoordinator`; the bytes stay
/// with the model runner.
pub(crate) struct KVCacheCoordinator {
    pool: BlockPool,
    attention: FullAttentionManager,
    recurrent: RecurrentStateManager,
    /// Key/value blocks and boundary state are kept for later requests here.
    prefix_caching: bool,
    /// A connector's store takes the boundary state of finished requests.
    store: bool,
    /// Whether the state at a shared-prefix junction is kept, which needs the local prefix
    /// cache; the one rule the scheduler and the manager both ask.
    shared_prefix_checkpoint: bool,
}

impl KVCacheCoordinator {
    pub(crate) fn new(
        specs: &[CacheSpec],
        config: &CacheConfig,
        store: bool,
    ) -> Result<(KVBytes, Self)> {
        if config.block_size == 0
            || config.bytes_per_block == 0
            || config.num_blocks > u32::MAX as usize
            || config.num_blocks == 0
            || config
                .num_blocks
                .checked_mul(config.bytes_per_block)
                .is_none_or(|n| n > isize::MAX as usize)
        {
            return Err(Error::Cache("invalid cache pool dimensions".into()));
        }
        let (layout, groups) = cache_layout(specs, config.block_size, Some(config.kv_cache_dtype))?;
        if layout.pool_block_bytes() != Some(config.bytes_per_block) {
            return Err(Error::Cache(
                "pool block does not match the attention layout".into(),
            ));
        }
        let recurrent = RecurrentStateManager::new(
            groups.len(),
            groups.first().map_or(0, |group| group.blocks_per_page),
        );
        let bytes = KVBytes::new(layout, config.bytes_per_block, groups, config.num_blocks);
        let coordinator = Self {
            pool: BlockPool::new(config.num_blocks),
            attention: FullAttentionManager::new(config.block_size),
            recurrent,
            prefix_caching: config.enable_prefix_caching,
            store,
            shared_prefix_checkpoint: config.enable_mamba_shared_prefix_checkpoint
                && config.enable_prefix_caching,
        };
        Ok((bytes, coordinator))
    }

    pub(crate) fn keeps_boundary_state(&self) -> bool {
        !self.recurrent.is_empty() && (self.prefix_caching || self.store)
    }

    pub(crate) fn shared_prefix_checkpoint(&self) -> bool {
        self.shared_prefix_checkpoint
    }

    pub(crate) fn num_state_groups(&self) -> usize {
        self.recurrent.num_groups()
    }

    pub(crate) fn blocks_per_page(&self) -> usize {
        self.recurrent.blocks_per_page()
    }

    pub(crate) fn block_size(&self) -> usize {
        self.attention.block_size()
    }

    #[cfg(test)]
    fn allocate_table(
        &mut self,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        let needed = self
            .attention
            .blocks_needed(table.len(), num_computed_tokens + num_new_tokens);
        if !self
            .recurrent
            .ensure_pool_capacity(&mut self.pool, needed, None, &[], 0)
        {
            return false;
        }
        self.attention.allocate(&mut self.pool, table, needed);
        true
    }

    /// Drops one hold on each block; a block a checkpoint also holds stays in the pool.
    pub(crate) fn release_blocks(&mut self, blocks: &[u32]) {
        for &id in blocks {
            self.pool.release(id as usize);
        }
    }

    #[cfg(test)]
    fn num_free_blocks(&self) -> usize {
        self.pool.num_free()
    }

    #[cfg(test)]
    fn cache_table(&mut self, table: &[u32], hashes: &[BlockHash], full_blocks: usize) {
        self.attention
            .cache_blocks(&mut self.pool, table, hashes, 0, full_blocks);
    }

    #[cfg(test)]
    fn allocate_pages(&mut self, states: &mut [StateBlocks]) -> bool {
        let needed = self.recurrent.blocks_needed(&self.pool, states, 0, false);
        if !self
            .recurrent
            .ensure_pool_capacity(&mut self.pool, needed, None, states, 0)
        {
            return false;
        }
        self.recurrent.allocate(&mut self.pool, states, 0, None);
        true
    }

    fn free_states(&mut self, states: &mut [StateBlocks]) {
        RecurrentStateManager::free_states(&mut self.pool, states);
    }

    pub(crate) fn take_zero_pages(&mut self) -> Vec<StatePage> {
        self.recurrent.take_zero_pages()
    }

    pub(crate) fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        self.recurrent.find_checkpoint(&mut self.pool, hash)
    }

    pub(crate) fn num_cached(&self) -> (usize, usize) {
        (self.pool.num_cached(), self.recurrent.num_checkpoints())
    }

    /// Blocks in use over all blocks, as vLLM's `KVCacheManager.usage`: only what live
    /// requests hold. Blocks that only checkpoints hold count as free, as vLLM's free queue
    /// holds its cached blocks while their hashes keep them reusable.
    pub(crate) fn usage(&self) -> f64 {
        let free = self.pool.num_free() + self.recurrent.num_checkpoint_blocks(&self.pool);
        1.0 - free as f64 / self.pool.num_blocks() as f64
    }

    #[cfg(test)]
    fn free_order(&self) -> Vec<u32> {
        self.pool.free_order()
    }

    /// Returns the resumable blocks and token count. The junction is the end of a
    /// longer KV hit with missing state, or zero when the groups agree.
    pub(crate) fn get_computed_blocks(&self, sequence: &Sequence) -> (BlockTable, usize, usize) {
        if !self.prefix_caching {
            return (Vec::new(), 0, 0);
        }
        let hashes = sequence.block_hashes();
        let mut hits = self.attention.find_longest_cache_hit(
            &self.pool,
            hashes,
            sequence.tokens().saturating_sub(1),
        );
        let usable = self.recurrent.find_longest_cache_hit(&hashes[..hits.len()]);
        let junction = if usable < hits.len() {
            hits.len() * self.block_size()
        } else {
            0
        };
        hits.truncate(usable);
        (hits, usable * self.block_size(), junction)
    }

    /// Admission reserves the entire prompt. An external hit extends the local KV
    /// prefix but supplies its own state, which must load into private pages.
    pub(crate) fn admit(
        &mut self,
        sequence: &mut Sequence,
        hits: BlockTable,
        external: usize,
    ) -> bool {
        debug_assert!(sequence.blocks.is_empty() && sequence.in_flight == 0);
        let local_blocks = hits.len();
        let local = local_blocks * self.block_size();
        let checkpoint = (external == 0 && !hits.is_empty() && !self.recurrent.is_empty())
            .then(|| sequence.block_hashes()[hits.len() - 1]);
        if !self.allocate_slots(sequence, sequence.tokens(), hits, checkpoint) {
            return false;
        }
        sequence.loading_from = (self.prefix_caching && external > 0).then_some(local_blocks);
        sequence.num_computed_tokens = local + external;
        sequence.num_cached_tokens = sequence.num_computed_tokens;
        true
    }

    pub(crate) fn prepare_step(&mut self, sequence: &mut Sequence, count: usize) -> bool {
        let start = sequence.num_computed_tokens + sequence.tokens_ahead;
        self.allocate_slots(sequence, start + count, Vec::new(), None)
    }

    /// Check every group before taking any blocks, then pin the hits before allocating
    /// from the free queue. A cached KV block can still be on that queue.
    fn allocate_slots(
        &mut self,
        sequence: &mut Sequence,
        tokens: usize,
        hits: BlockTable,
        checkpoint: Option<BlockHash>,
    ) -> bool {
        let step = sequence.steps;
        let touched = hits
            .iter()
            .filter(|&&id| self.pool.ref_count(id) == 0)
            .count();
        let kv = self
            .attention
            .blocks_needed(sequence.blocks.len() + hits.len(), tokens);
        let state =
            self.recurrent
                .blocks_needed(&self.pool, &sequence.state, step, checkpoint.is_some());
        if !self.recurrent.ensure_pool_capacity(
            &mut self.pool,
            touched + kv + state,
            checkpoint,
            &sequence.state,
            step,
        ) {
            return false;
        }
        if sequence.block_size == 0 {
            sequence.set_block_size(self.block_size());
        }
        if !hits.is_empty() {
            for &id in &hits {
                self.pool.touch(id as usize);
            }
            sequence.blocks = hits;
        }
        sequence
            .state
            .resize(self.recurrent.num_groups(), StateBlocks::default());
        self.recurrent
            .allocate(&mut self.pool, &mut sequence.state, step, checkpoint);
        self.attention
            .allocate(&mut self.pool, &mut sequence.blocks, kv);
        true
    }

    pub(crate) fn cache_blocks(
        &mut self,
        sequence: &mut Sequence,
        computed: Range<usize>,
        completed_steps: usize,
    ) {
        let block_size = self.block_size();
        let imported = sequence.loading_from.take();
        if self.prefix_caching {
            self.attention.cache_blocks(
                &mut self.pool,
                &sequence.blocks,
                &sequence.block_hashes,
                imported.unwrap_or(computed.start / block_size),
                computed.end / block_size,
            );
        }
        if self.keeps_boundary_state() {
            if imported.is_some() {
                // The state after zero steps is the connector's loaded read page.
                self.keep_checkpoint(sequence, computed.start, 0);
            }
            if computed.end.is_multiple_of(block_size) {
                self.keep_checkpoint(sequence, computed.end, completed_steps);
            }
        }
    }

    fn before_tail(&self, sequence: &Sequence, boundary: usize) -> bool {
        self.shared_prefix_checkpoint
            && sequence.shared_prefix_boundary == 0
            && sequence.num_cached_tokens == 0
            && boundary >= PRIVATE_TAIL
            && sequence.num_prompt_tokens().saturating_sub(boundary) >= PRIVATE_TAIL
    }

    /// Last eligible fallback. Only split if a full set of replacement pages
    /// fits after reserving the prompt and both live states.
    pub(crate) fn prefill_checkpoint(&self, sequence: &Sequence) -> Option<usize> {
        let limit = sequence.num_prompt_tokens().saturating_sub(PRIVATE_TAIL);
        let boundary = limit - limit % self.block_size();
        (self.before_tail(sequence, boundary)
            && !self.recurrent.is_empty()
            && self.pool.num_free() >= self.num_state_groups() * self.blocks_per_page())
        .then_some(boundary)
    }

    fn keep_checkpoint(
        &mut self,
        sequence: &mut Sequence,
        boundary: usize,
        completed_steps: usize,
    ) {
        let hash = sequence.block_hashes[boundary / self.block_size() - 1];
        let kind = if self.shared_prefix_checkpoint && boundary == sequence.shared_prefix_boundary {
            Boundary::Shared
        } else if self.before_tail(sequence, boundary) {
            Boundary::BeforeTail
        } else {
            Boundary::Latest
        };
        self.recurrent
            .keep_checkpoint(&mut self.pool, sequence, hash, completed_steps, kind);
    }

    pub(crate) fn release_except_prefix(&mut self, sequence: &mut Sequence, keep: usize) {
        debug_assert_eq!(sequence.in_flight, 0);
        // Evict the tail first: every reusable prefix depends on the earliest blocks.
        for id in sequence.blocks.drain(keep..).rev() {
            self.pool.release(id as usize);
        }
        self.free_states(&mut sequence.state);
    }

    pub(crate) fn free_sequence(&mut self, sequence: &mut Sequence) {
        self.release_except_prefix(sequence, 0);
        sequence.num_computed_tokens = 0;
        sequence.loading_from = None;
        sequence.num_cached_tokens = 0;
        sequence.steps = 0;
        sequence.replaceable_checkpoint = None;
        sequence.shared_prefix_boundary = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::block_pool::hash_block_tokens;
    use crate::engine::context::ForwardContext;
    use crate::engine::kv_bytes::CacheStore;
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

    fn with_pages(cache: &mut KVCacheCoordinator, id: u64) -> Sequence {
        let mut seq = Sequence::new(id, vec![1; 12], SamplingParams::default(), Rng::new(0));
        seq.set_block_size(cache.block_size());
        seq.state
            .resize(cache.num_state_groups(), StateBlocks::default());
        assert!(cache.allocate_pages(&mut seq.state));
        assert_eq!(cache.take_zero_pages().len(), 2 * cache.num_state_groups());
        seq
    }

    #[test]
    fn grows_a_table_with_the_sequence() {
        let (mut bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &config(8), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_table(&mut table, 0, 3));
        assert_eq!(table, [0]);
        assert!(manager.allocate_table(&mut table, 3, 2));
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
        let (_bytes, mut manager) = KVCacheCoordinator::new(&[kv()], &config(2), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_table(&mut table, 0, 8));
        assert_eq!(table.len(), 2);
        assert!(!manager.allocate_table(&mut table, 8, 1));
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn hands_out_freed_blocks_in_the_order_they_were_released() {
        let (_bytes, mut manager) = KVCacheCoordinator::new(&[kv()], &config(3), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_table(&mut table, 0, 12));
        assert_eq!(table, [0, 1, 2]);
        manager.release_blocks(&[1]);
        manager.release_blocks(&[0]);
        assert_eq!(manager.free_order(), vec![1, 0]);
        let mut again = BlockTable::new();
        assert!(manager.allocate_table(&mut again, 0, 4));
        assert_eq!(again, [1]);
        let mut next = BlockTable::new();
        assert!(manager.allocate_table(&mut next, 0, 4));
        assert_eq!(next, [0]);
        assert_eq!(manager.num_free_blocks(), 0);
        manager.release_blocks(&[2]);
        manager.release_blocks(&next);
        assert_eq!(manager.free_order(), vec![2, 0]);
    }

    /// Runs `f` on the pieces of layer 0's state that one sequence reads in page `read` and writes
    /// in page `write`, lent as `CacheStore::state_pages` lends a step's pages; a page is two
    /// blocks, as the `state` fixture lays it out.
    fn with_state<R>(
        store: &mut CacheStore<'_>,
        read: &[u32],
        write: &[u32],
        f: impl FnOnce(&[&[f32]], &mut [&mut [f32]]) -> R,
    ) -> R {
        let blocks = [read, write].concat();
        let ctx = ForwardContext {
            tokens: &[],
            positions: &[],
            queries: &[0, 0],
            slot_mapping: &[],
            seq_lens: &[0],
            block_tables: &[],
            state_groups: 1,
            state_page: 2,
            state_blocks: &blocks,
            logits_indices: &[],
        };
        let mut pages = store.state_pages((0, 0), &ctx);
        let (previous, written) = pages.sequence(0);
        f(previous, written)
    }

    #[test]
    fn hands_out_zeroed_state_pages_in_pairs_and_swaps_them() {
        let (mut bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &config(4), false).unwrap();
        let mut states = vec![StateBlocks::default()];
        assert_eq!(states[0].pair(0), None);
        assert!(manager.allocate_pages(&mut states));
        bytes.zero_state_pages(&manager.take_zero_pages());
        assert_eq!(states[0].pair(0).map(|(r, _)| r.len()), Some(2));
        let (read, write) = {
            let (read, write) = states[0].pair(0).unwrap();
            (read.to_vec(), write.to_vec())
        };
        let (read, write) = (read.as_slice(), write.as_slice());
        {
            let mut store = bytes.store();
            with_state(&mut store, read, write, |previous, written| {
                assert!(previous.iter().all(|part| part.iter().all(|&v| v == 0.0)));
                assert_eq!(
                    written.iter().map(|part| part.len()).collect::<Vec<_>>(),
                    [8, 8, 8, 1]
                );
            });
            with_state(&mut store, read, write, |_, written| written[0].fill(1.0));
            with_state(&mut store, read, write, |previous, written| {
                assert!(previous.iter().all(|part| part.iter().all(|&v| v == 0.0)));
                assert!(written[0].iter().all(|&v| v == 1.0));
                assert!(written[1].iter().all(|&v| v == 0.0));
            });
        }
        let (next_read, next_write) = states[0].pair(1).unwrap();
        assert_eq!((next_read, next_write), (write, read));
        manager.free_states(&mut states);
        assert_eq!(states[0].pair(0), None);
        assert!(manager.allocate_pages(&mut states));
        bytes.zero_state_pages(&manager.take_zero_pages());
        let (read, write) = states[0].pair(0).unwrap();
        let mut store = bytes.store();
        for (a, b) in [(read, write), (write, read)] {
            with_state(&mut store, a, b, |previous, written| {
                let zeros = |part: &[f32]| part.iter().all(|&v| v == 0.0);
                assert!(previous.iter().all(|part| zeros(part)));
                assert!(written.iter().all(|part| zeros(part)));
            });
        }
    }

    #[test]
    fn a_state_page_spans_blocks_that_need_not_be_adjacent() {
        // Leave the pool with four free blocks in a non-contiguous order.
        let (_bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &config(5), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_table(&mut table, 0, 20));
        manager.release_blocks(&[1, 3, 2, 4]);
        let mut states = vec![StateBlocks::default()];
        assert!(manager.allocate_pages(&mut states));
        let (read, write) = states[0].pair(0).unwrap();
        assert_eq!((read.len(), write.len()), (2, 2));
        assert_eq!(read, &[1, 3]);
        assert_eq!(write, &[2, 4]);
        assert_eq!(manager.num_free_blocks(), 0);
    }

    #[test]
    fn every_group_draws_from_the_one_pool() {
        let (_bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), small_state()], &config(3), false).unwrap();
        assert!(manager.allocate_pages(&mut [StateBlocks::default()]));
        let mut table = BlockTable::new();
        assert!(manager.allocate_table(&mut table, 0, 4));
        assert_eq!(manager.num_free_blocks(), 0);
        assert!(!manager.allocate_table(&mut table, 8, 1));
        assert!(!manager.allocate_pages(&mut [StateBlocks::default()]));
    }

    #[test]
    fn a_page_that_cannot_be_finished_gives_its_blocks_back() {
        let (_bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &config(3), false).unwrap();
        let mut states = vec![StateBlocks::default()];
        assert!(!manager.allocate_pages(&mut states));
        assert_eq!(states[0].pair(0), None);
        assert_eq!(manager.num_free_blocks(), 3);
    }

    #[test]
    fn a_step_is_refused_before_anything_changes_when_the_pool_is_short() {
        // The prompt takes the whole pool, so the next key/value block cannot be had; the
        // kept boundary state it could swap out is the block the step still writes.
        for (num_blocks, admitted) in [(4, false), (5, true)] {
            let (_, mut cache) =
                KVCacheCoordinator::new(&[kv(), small_state()], &caching(num_blocks), false)
                    .unwrap();
            let mut seq = Sequence::new(1, vec![7; 8], SamplingParams::default(), Rng::new(0));
            seq.set_block_size(4);
            assert!(cache.admit(&mut seq, Vec::new(), 0));
            assert_eq!(cache.take_zero_pages().len(), 2);
            assert_eq!(cache.num_free_blocks(), num_blocks - 4);
            // The prompt's first half ran and kept the state of its boundary; the second
            // half then reads, as the scheduler advances the step counter.
            assert!(cache.prepare_step(&mut seq, 4));
            seq.num_computed_tokens = 4;
            seq.steps = 1;
            cache.cache_blocks(&mut seq, 0..4, 1);
            assert!(cache.prepare_step(&mut seq, 4));
            seq.num_computed_tokens = 8;
            seq.steps = 2;
            seq.push(7);
            assert_eq!(cache.prepare_step(&mut seq, 1), admitted);
            assert!(cache.take_zero_pages().is_empty());
            if admitted {
                // The kept state was reclaimed rather than swapped, and its block pays for
                // the key/value row.
                assert_eq!(seq.blocks.len(), 3);
                assert!(cache.find_checkpoint(seq.block_hashes()[0]).is_none());
            } else {
                assert_eq!(seq.blocks.len(), 2);
                assert_eq!(seq.num_computed_tokens, 8);
                assert_eq!(cache.num_free_blocks(), 0);
                assert_eq!(cache.num_cached(), (1, 1));
            }
        }
    }

    #[test]
    fn a_kept_checkpoint_pays_for_another_sequence_prompt() {
        let (_, mut cache) =
            KVCacheCoordinator::new(&[kv(), small_state()], &caching(5), false).unwrap();
        let mut first = Sequence::new(1, vec![7; 4], SamplingParams::default(), Rng::new(0));
        first.set_block_size(4);
        assert!(cache.admit(&mut first, Vec::new(), 0));
        first.num_computed_tokens = 4;
        cache.cache_blocks(&mut first, 0..4, 1);
        // The read page returns; the kept one stays held by the cache.
        cache.free_states(&mut first.state);
        assert_eq!(cache.num_free_blocks(), 3);
        let mut second = Sequence::new(2, vec![5; 8], SamplingParams::default(), Rng::new(0));
        second.set_block_size(4);
        assert!(cache.admit(&mut second, Vec::new(), 0));
        assert!(cache.find_checkpoint(first.block_hashes()[0]).is_none());
        assert_eq!(cache.num_cached(), (1, 0));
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
        let (_, mut cache) = KVCacheCoordinator::new(&[kv()], &caching(3), false).unwrap();
        let mut first = Sequence::new(
            1,
            vec![1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            SamplingParams::default(),
            Rng::new(0),
        );
        first.set_block_size(4);
        let mut table = BlockTable::new();
        assert!(cache.allocate_table(&mut table, 0, 12));
        cache.cache_table(&table, first.block_hashes(), 3);
        cache.release_blocks(&table);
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
        assert!(cache.admit(&mut second, hits, 0));
        assert!(cache.take_zero_pages().is_empty());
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
        assert!(cache.allocate_table(&mut fresh, 0, 4));
        assert_eq!(fresh, [2]);
        assert_eq!(cache.num_cached(), (2, 0));
        assert_eq!(cache.get_computed_blocks(&first), (vec![0, 1], 8, 0));
    }

    #[test]
    fn kept_checkpoints_do_not_count_as_usage() {
        let (_, mut cache) = KVCacheCoordinator::new(&[kv(), state()], &caching(5), false).unwrap();
        let mut seq = with_pages(&mut cache, 1);
        assert_eq!(cache.num_free_blocks(), 1);
        assert!(cache.usage() > 0.0);
        let hash = seq.block_hashes()[0];
        seq.num_computed_tokens = 4;
        cache.cache_blocks(&mut seq, 0..4, 1);
        assert_eq!(cache.num_cached(), (0, 1));
        // The request finished, leaving a checkpoint. Its blocks count as free, as vLLM's
        // cached blocks do, so an idle engine reports no usage.
        cache.free_sequence(&mut seq);
        assert_eq!(cache.num_free_blocks(), 3);
        assert_eq!(cache.usage(), 0.0);
        assert!(cache.find_checkpoint(hash).is_some());
    }

    #[test]
    fn keeps_the_state_at_a_boundary_until_it_is_replaced_or_evicted() {
        let (_bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &caching(5), false).unwrap();
        let mut seq = with_pages(&mut manager, 1);
        assert_eq!(manager.num_free_blocks(), 1);
        let hash = seq.block_hashes()[0];
        seq.num_computed_tokens = 4;
        manager.cache_blocks(&mut seq, 0..4, 1);
        assert_eq!(seq.replaceable_checkpoint, Some(hash));
        assert_eq!(manager.num_cached(), (0, 1));
        // The sequence gives up its pages; the kept ones stay held by the cache.
        manager.free_sequence(&mut seq);
        assert_eq!(manager.num_free_blocks(), 3);
        let kept = manager.find_checkpoint(hash).expect("the boundary is kept");
        assert_eq!(kept.len(), 1);
        // Finding it holds it for one more sequence; that hold goes back here.
        manager.release_blocks(&kept[0]);
        assert!(manager.find_checkpoint(12).is_none());

        // Three blocks are free; two more state pages need four, so the boundary is evicted.
        let mut more = vec![StateBlocks::default()];
        assert!(manager.allocate_pages(&mut more));
        assert_eq!(manager.num_free_blocks(), 1);
        assert!(manager.find_checkpoint(hash).is_none());
        assert_eq!(manager.num_cached(), (0, 0));
        manager.free_states(&mut more);
        assert_eq!(manager.num_free_blocks(), 5);
    }

    #[test]
    fn a_replaced_checkpoint_can_only_be_retired_by_its_publisher() {
        let (_, mut cache) = KVCacheCoordinator::new(&[kv(), state()], &caching(8), false).unwrap();
        let mut a = with_pages(&mut cache, 1);
        let mut b = with_pages(&mut cache, 2);
        a.num_computed_tokens = 4;
        b.num_computed_tokens = 4;
        cache.cache_blocks(&mut a, 0..4, 1);
        cache.cache_blocks(&mut b, 0..4, 1);
        a.num_computed_tokens = 8;
        cache.cache_blocks(&mut a, 4..8, 2);
        assert_eq!(cache.num_cached(), (0, 2));
        cache.free_sequence(&mut a);
        cache.free_sequence(&mut b);
        assert_eq!(cache.num_free_blocks(), 4);
        let mut table = Vec::new();
        assert!(cache.allocate_table(&mut table, 0, 32));
        cache.release_blocks(&table);
        assert_eq!(cache.num_free_blocks(), 8);
        assert_eq!(cache.num_cached(), (0, 0));
    }

    #[test]
    fn a_lagging_sibling_cannot_retire_the_fallback_by_crossing_it() {
        let (_, mut cache) =
            KVCacheCoordinator::new(&[kv(), state()], &shared(256), false).unwrap();
        let sibling = |id: u64| {
            let mut prompt = vec![1; 384];
            prompt[320] = id as u32;
            let mut seq = Sequence::new(id, prompt, SamplingParams::default(), Rng::new(0));
            seq.set_block_size(4);
            seq
        };
        let advance = |cache: &mut KVCacheCoordinator, seq: &mut Sequence| {
            let start = seq.num_computed_tokens;
            assert!(cache.prepare_step(seq, 128));
            seq.steps += 1;
            seq.num_computed_tokens += 128;
            cache.cache_blocks(seq, start..start + 128, seq.steps);
        };

        let mut first = sibling(1);
        assert!(cache.admit(&mut first, Vec::new(), 0));
        advance(&mut cache, &mut first);
        let mut other = sibling(2);
        let (hits, tokens, _) = cache.get_computed_blocks(&other);
        assert_eq!(tokens, 128);
        assert!(cache.admit(&mut other, hits, 0));

        // The leader leaves a fallback at 256. The sibling later publishes that same
        // boundary as an ordinary step and then moves into its own private suffix.
        for seq in [&mut first, &mut other] {
            advance(&mut cache, seq);
            advance(&mut cache, seq);
            cache.free_sequence(seq);
        }
        let (_, tokens, junction) = cache.get_computed_blocks(&sibling(3));
        assert_eq!((tokens, junction), (256, 320));
        assert_eq!(cache.usage(), 0.0);
    }

    #[test]
    fn only_one_fallback_survives_and_it_leaves_before_an_older_shared_junction() {
        let (_, mut cache) = KVCacheCoordinator::new(&[kv(), state()], &shared(16), false).unwrap();
        let mut learned = with_pages(&mut cache, 0);
        let junction = learned.block_hashes()[0];
        learned.shared_prefix_boundary = 4;
        cache.keep_checkpoint(&mut learned, 4, 1);
        cache.free_sequence(&mut learned);

        let mut earlier = Vec::new();
        for id in 2..=3 {
            let mut seq = Sequence::new(
                id,
                vec![id as u32; 384],
                SamplingParams::default(),
                Rng::new(0),
            );
            seq.set_block_size(4);
            seq.state.resize(1, StateBlocks::default());
            assert!(cache.allocate_pages(&mut seq.state));
            cache.keep_checkpoint(&mut seq, 256, 1);
            cache.keep_checkpoint(&mut seq, 384, 2);
            earlier.push(seq.block_hashes()[63]);
            cache.free_sequence(&mut seq);
        }
        // One junction, two tips and the more recent fallback, each spanning two blocks.
        assert_eq!(cache.num_cached(), (0, 4));
        assert_eq!(cache.usage(), 0.0);
        assert!(cache.find_checkpoint(earlier[0]).is_none());
        let held = cache.find_checkpoint(earlier[1]).unwrap();
        cache.release_blocks(&held[0]);
        assert_eq!(cache.num_free_blocks(), 8);
        let mut table = Vec::new();
        assert!(!cache.allocate_table(&mut table, 0, 17 * 4));
        assert_eq!(cache.num_cached(), (0, 4));
        assert!(cache.allocate_table(&mut table, 0, 10 * 4));
        assert!(cache.find_checkpoint(earlier[1]).is_none());
        let held = cache.find_checkpoint(junction).unwrap();
        cache.release_blocks(&held[0]);
        cache.release_blocks(&table);
    }

    #[test]
    fn a_shared_checkpoint_survives_its_sequences_next_boundary_and_leaves_under_pressure() {
        assert!(
            !KVCacheCoordinator::new(&[kv(), state()], &caching(8), false)
                .unwrap()
                .1
                .shared_prefix_checkpoint()
        );
        let (_, mut cache) = KVCacheCoordinator::new(&[kv(), state()], &shared(8), false).unwrap();
        assert!(cache.shared_prefix_checkpoint());
        let mut seq = with_pages(&mut cache, 1);
        let [first, junction, last] = seq.block_hashes().try_into().unwrap();
        seq.shared_prefix_boundary = 8;
        seq.num_computed_tokens = 4;
        cache.cache_blocks(&mut seq, 0..4, 1);
        seq.num_computed_tokens = 8;
        cache.cache_blocks(&mut seq, 4..8, 2);
        // The shared keep leaves the sequence's replaceable checkpoint as it was.
        assert_eq!(seq.replaceable_checkpoint, Some(first));
        seq.num_computed_tokens = 12;
        cache.cache_blocks(&mut seq, 8..12, 3);
        assert_eq!(seq.replaceable_checkpoint, Some(last));
        assert!(cache.find_checkpoint(first).is_none());
        let kept = cache
            .find_checkpoint(junction)
            .expect("the junction is kept");
        cache.release_blocks(&kept[0]);
        cache.free_sequence(&mut seq);

        // New state pages press the pool; the shared checkpoint leaves like any other,
        // least recently used first.
        let mut more = [StateBlocks::default()];
        assert!(cache.allocate_pages(&mut more));
        assert_eq!(cache.num_free_blocks(), 0);
        assert_eq!(cache.num_cached(), (0, 2));
        let mut other = [StateBlocks::default()];
        assert!(cache.allocate_pages(&mut other));
        assert!(cache.find_checkpoint(junction).is_none());
        assert!(cache.find_checkpoint(last).is_none());
    }

    #[test]
    fn a_later_publisher_cannot_turn_a_shared_junction_into_a_private_checkpoint() {
        let (_, mut cache) = KVCacheCoordinator::new(&[kv(), state()], &shared(8), false).unwrap();
        let mut first = with_pages(&mut cache, 1);
        let mut other = with_pages(&mut cache, 2);
        first.shared_prefix_boundary = 4;
        first.num_computed_tokens = 4;
        cache.cache_blocks(&mut first, 0..4, 1);

        // The other request was already running when the junction was discovered.
        other.num_computed_tokens = 4;
        cache.cache_blocks(&mut other, 0..4, 1);
        other.num_computed_tokens = 8;
        cache.cache_blocks(&mut other, 4..8, 2);
        assert_eq!(
            cache
                .recurrent
                .find_longest_cache_hit(&first.block_hashes()[..1]),
            1
        );
        assert_eq!(
            cache.recurrent.find_longest_cache_hit(other.block_hashes()),
            2
        );
    }

    #[test]
    fn a_failed_admission_never_acquires_the_shorter_joint_hit() {
        let (_, mut cache) =
            KVCacheCoordinator::new(&[kv(), small_state()], &caching(5), true).unwrap();
        let mut seq = Sequence::new(1, vec![1; 9], SamplingParams::default(), Rng::new(0));
        seq.set_block_size(4);
        let mut table = Vec::new();
        assert!(cache.allocate_table(&mut table, 0, 8));
        cache.cache_table(&table, seq.block_hashes(), 2);
        let mut publisher = with_pages(&mut cache, 2);
        publisher.num_computed_tokens = 4;
        cache.cache_blocks(&mut publisher, 0..4, 1);
        cache.release_blocks(&table);
        let order = cache.free_order();
        for _ in 0..100 {
            let (hits, tokens, junction) = cache.get_computed_blocks(&seq);
            assert_eq!((hits.len(), tokens, junction), (1, 4, 8));
            assert!(!cache.admit(&mut seq, hits, 0));
            assert!(cache.take_zero_pages().is_empty());
            assert_eq!(cache.free_order(), order);
            assert!(seq.blocks.is_empty() && seq.state.is_empty());
            assert_eq!((seq.num_computed_tokens, seq.num_cached_tokens), (0, 0));
        }
        cache.free_sequence(&mut publisher);
        let (hits, _, _) = cache.get_computed_blocks(&seq);
        assert!(cache.admit(&mut seq, hits, 4));
        assert_eq!(cache.take_zero_pages().len(), 2);
        let previous = cache.find_checkpoint(seq.block_hashes()[0]);
        assert!(previous.is_none());
        assert_eq!(seq.num_cached_tokens, 8);
        cache.free_sequence(&mut seq);
        assert_eq!(cache.num_free_blocks(), 5);
        assert_eq!(cache.get_computed_blocks(&seq).1, 0);
    }

    #[test]
    fn zeroing_skips_borrowed_pages_and_includes_their_private_replacements() {
        let (_, mut cache) =
            KVCacheCoordinator::new(&[kv(), state(), state()], &caching(24), false).unwrap();
        let mut first = Sequence::new(1, vec![1; 4], SamplingParams::default(), Rng::new(0));
        assert!(cache.admit(&mut first, Vec::new(), 0));
        assert_eq!(cache.take_zero_pages().len(), 4);
        first.num_computed_tokens = 4;
        cache.cache_blocks(&mut first, 0..4, 1);
        cache.free_sequence(&mut first);

        let mut readers = [2, 3].map(|id| {
            let mut seq = Sequence::new(id, vec![1; 6], SamplingParams::default(), Rng::new(0));
            seq.set_block_size(4);
            let (hits, tokens, junction) = cache.get_computed_blocks(&seq);
            assert_eq!((tokens, junction), (4, 0));
            assert!(cache.admit(&mut seq, hits, 0));
            seq
        });
        let zero = cache.take_zero_pages();
        assert_eq!(zero.len(), 4);
        assert!(cache.take_zero_pages().is_empty());
        for group in 0..2 {
            let (shared, a) = readers[0].state[group].pair(0).unwrap();
            let (other, b) = readers[1].state[group].pair(0).unwrap();
            assert_eq!(shared, other);
            assert_eq!(shared.len(), 2);
            assert_ne!(a, b);
            assert_eq!(zero[group], a);
            assert_eq!(zero[group + 2], b);
        }

        let [first, second] = &mut readers;
        first.num_computed_tokens += 1;
        first.steps = 1;
        assert!(cache.prepare_step(first, 1));
        let zero = cache.take_zero_pages();
        assert_eq!(zero.len(), 2);
        for (group, page) in zero.iter().enumerate() {
            assert_eq!(page, first.state[group].pair(1).unwrap().1);
            assert_ne!(page, second.state[group].pair(0).unwrap().0);
        }
    }

    #[test]
    fn unequal_state_fragment_counts_are_rejected() {
        assert!(
            KVCacheCoordinator::new(&[kv(), state(), small_state()], &caching(8), false).is_err()
        );
    }
}
