use crate::config::CacheConfig;
use crate::engine::model_runner::BatchEntry;
use crate::engine::sequence::Sequence;
use crate::error::Error;
use crate::error::Result;
use crate::kernels::CacheFormat;
use crate::kernels::KvLayout;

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

pub(crate) fn cache_layout(
    specs: &[CacheSpec],
    block_tokens: usize,
    format: CacheFormat,
) -> Result<(KvLayout, Vec<StateGroup>)> {
    let mut attention = specs.iter().filter_map(|spec| match *spec {
        CacheSpec::FullAttention {
            layers,
            kv_heads,
            head_dim,
        } => Some(KvLayout {
            n_kv_heads: kv_heads,
            head_dim,
            block_tokens,
            pages_per_block: layers,
            format,
        }),
        CacheSpec::RecurrentState { .. } => None,
    });
    let layout = attention
        .next()
        .ok_or_else(|| Error::Cache("missing attention cache".into()))?;
    if attention.next().is_some() {
        return Err(Error::Cache("multiple attention caches".into()));
    }
    let bytes = layout
        .pool_block_bytes()
        .ok_or_else(|| Error::Cache("invalid attention cache dimensions".into()))?;
    let mut groups = Vec::new();
    for spec in specs {
        if let CacheSpec::RecurrentState {
            layers,
            bytes_per_sequence,
        } = *spec
        {
            groups.push(state_group(layers, bytes_per_sequence, bytes)?);
        }
    }
    if groups
        .windows(2)
        .any(|g| g[0].blocks_per_page != g[1].blocks_per_page)
    {
        return Err(Error::Cache(
            "recurrent groups need a common number of blocks per page".into(),
        ));
    }
    Ok((layout, groups))
}

/// The cache policy over the block pool, as vLLM v1's `KVCacheCoordinator`; the bytes stay
/// with the model runner.
pub(super) struct KVCacheCoordinator {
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
    pub(super) fn new(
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
        let (layout, groups) = cache_layout(specs, config.block_size, config.kv_cache_dtype)?;
        if layout.pool_block_bytes() != Some(config.bytes_per_block) {
            return Err(Error::Cache(
                "pool block does not match the attention layout".into(),
            ));
        }
        let bytes = KVBytes::new(
            layout,
            config.bytes_per_block,
            groups.clone(),
            config.num_blocks,
        );
        let coordinator = Self {
            pool: BlockPool::new(config.num_blocks),
            attention: FullAttentionManager::new(config.block_size),
            recurrent: RecurrentStateManager::new(groups),
            prefix_caching: config.enable_prefix_caching,
            store,
            shared_prefix_checkpoint: config.enable_mamba_shared_prefix_checkpoint
                && config.enable_prefix_caching,
        };
        Ok((bytes, coordinator))
    }

    pub(super) fn keeps_boundary_state(&self) -> bool {
        !self.recurrent.is_empty() && (self.prefix_caching || self.store)
    }

    pub(super) fn shared_prefix_checkpoint(&self) -> bool {
        self.shared_prefix_checkpoint
    }

    /// Whether a request may start from blocks kept in this cache.
    fn caches_prefixes(&self) -> bool {
        self.prefix_caching
    }

    pub(super) fn num_state_groups(&self) -> usize {
        self.recurrent.num_groups()
    }

    pub(super) fn blocks_per_page(&self) -> usize {
        self.recurrent.blocks_per_page()
    }

    pub(super) fn block_size(&self) -> usize {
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
            .blocks_needed(table.len(), num_computed_tokens, num_new_tokens);
        if !self.recurrent.reserve(&mut self.pool, needed, None, &[], 0) {
            return false;
        }
        self.attention
            .allocate(&mut self.pool, table, num_computed_tokens, num_new_tokens);
        true
    }

    pub(super) fn free(&mut self, blocks: &[u32]) {
        for &id in blocks {
            self.pool.release(id as usize);
        }
    }

    #[cfg(test)]
    fn num_free_blocks(&self) -> usize {
        self.pool.num_free()
    }

    #[cfg(test)]
    fn cache_blocks(&mut self, table: &[u32], hashes: &[BlockHash], full_blocks: usize) {
        self.attention
            .cache_blocks(&mut self.pool, table, hashes, 0, full_blocks);
    }

    #[cfg(test)]
    fn allocate_pages(&mut self, states: &mut [StateBlocks]) -> Option<Vec<StatePage>> {
        let needed = self.recurrent.blocks_needed(&self.pool, states, 0, false);
        if !self
            .recurrent
            .reserve(&mut self.pool, needed, None, states, 0)
        {
            return None;
        }
        Some(self.recurrent.allocate(&mut self.pool, states, 0, None))
    }

    fn free_state(&mut self, states: &mut [StateBlocks]) {
        RecurrentStateManager::free(&mut self.pool, states);
    }

    pub(super) fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        self.recurrent.find_checkpoint(&mut self.pool, hash)
    }

    fn keep_checkpoint(
        &mut self,
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
        previous: &mut Option<BlockHash>,
    ) {
        self.recurrent
            .keep_checkpoint(&mut self.pool, hash, step, states, previous);
    }

    fn keep_shared_checkpoint(&mut self, hash: BlockHash, step: usize, states: &mut [StateBlocks]) {
        self.recurrent
            .keep_shared_checkpoint(&mut self.pool, hash, step, states);
    }

    pub(super) fn num_cached(&self) -> (usize, usize) {
        (self.pool.num_cached(), self.recurrent.num_checkpoints())
    }

    #[cfg(test)]
    fn free_order(&self) -> Vec<u32> {
        self.pool.free_order()
    }

    pub(super) fn complete(
        &mut self,
        sequences: &mut [Sequence],
        entries: &[BatchEntry],
        dropped: &[usize],
    ) -> Vec<usize> {
        let mut drained = Vec::new();
        for entry in entries {
            let sequence = &mut sequences[entry.index];
            sequence.in_flight -= 1;
            sequence.tokens_ahead -= entry.count;
            sequence.sampling_in_flight -= entry.samples() as usize;
            if sequence.is_finished() {
                if sequence.in_flight == 0 {
                    drained.push(entry.index);
                }
            } else if !dropped.contains(&entry.index) {
                let start_block = sequence.num_computed_tokens / self.block_size();
                sequence.num_computed_tokens += entry.count;
                self.keep(sequence, entry.step, start_block);
            }
        }
        drained
    }

    pub(super) fn get_computed_blocks(&self, sequence: &Sequence) -> (BlockTable, usize, usize) {
        if !self.prefix_caching {
            return (Vec::new(), 0, 0);
        }
        let limit = sequence.tokens().saturating_sub(1) / self.block_size();
        let mut hits = Vec::new();
        for &hash in sequence.block_hashes().iter().take(limit) {
            let Some(id) = self.pool.cached_block(hash) else {
                break;
            };
            hits.push(id as u32);
        }
        let mut junction = 0;
        if !self.recurrent.is_empty() {
            let found = hits.len() * self.block_size();
            while !hits.is_empty()
                && !self
                    .recurrent
                    .contains(sequence.block_hashes()[hits.len() - 1])
            {
                hits.pop();
            }
            debug_assert_eq!(found % self.block_size(), 0);
            junction = found;
        }
        let tokens = hits.len() * self.block_size();
        (hits, tokens, junction)
    }

    /// Reserve the prompt, its two live state pages and all borrowed blocks together.
    pub(super) fn admit(
        &mut self,
        sequence: &mut Sequence,
        hits: BlockTable,
        external: usize,
    ) -> Option<Vec<StatePage>> {
        debug_assert!(sequence.blocks.is_empty() && sequence.in_flight == 0);
        let local = hits.len() * self.block_size();
        let checkpoint = if external == 0 && !hits.is_empty() && !self.recurrent.is_empty() {
            Some(sequence.block_hashes()[hits.len() - 1])
        } else {
            None
        };
        let touched = hits
            .iter()
            .filter(|&&id| self.pool.ref_count(id) == 0)
            .count();
        let tokens = sequence.tokens();
        let needed = touched
            + self.attention.blocks_needed(hits.len(), 0, tokens)
            + self
                .recurrent
                .blocks_needed(&self.pool, &[], 0, checkpoint.is_some());
        if !self
            .recurrent
            .reserve(&mut self.pool, needed, checkpoint, &[], 0)
        {
            return None;
        }
        for &id in &hits {
            self.pool.touch(id as usize);
        }
        let read = checkpoint.map(|hash| self.find_checkpoint(hash).expect("reserved checkpoint"));
        sequence
            .state
            .resize(self.recurrent.num_groups(), StateBlocks::default());
        let fresh = self
            .recurrent
            .allocate(&mut self.pool, &mut sequence.state, 0, read);
        sequence.blocks = hits;
        self.attention
            .allocate(&mut self.pool, &mut sequence.blocks, 0, tokens);
        sequence.num_computed_tokens = local + external;
        sequence.num_cached_tokens = sequence.num_computed_tokens;
        Some(fresh)
    }

    /// Reserves the step's key/value blocks and state pages before the runner sees them.
    pub(super) fn prepare_step(
        &mut self,
        sequence: &mut Sequence,
        count: usize,
    ) -> Option<Vec<StatePage>> {
        if sequence.block_size == 0 {
            sequence.set_block_size(self.block_size());
        }
        let start = sequence.num_computed_tokens + sequence.tokens_ahead;
        let step = sequence.steps;
        let needed = self
            .attention
            .blocks_needed(sequence.blocks.len(), start, count)
            + self
                .recurrent
                .blocks_needed(&self.pool, &sequence.state, step, false);
        if !self
            .recurrent
            .reserve(&mut self.pool, needed, None, &sequence.state, step)
        {
            return None;
        }
        sequence
            .state
            .resize(self.recurrent.num_groups(), StateBlocks::default());
        let fresh = self
            .recurrent
            .allocate(&mut self.pool, &mut sequence.state, step, None);
        self.attention
            .allocate(&mut self.pool, &mut sequence.blocks, start, count);
        Some(fresh)
    }

    fn keep(&mut self, sequence: &mut Sequence, step: usize, start_block: usize) {
        let block_size = self.block_size();
        let full_blocks = sequence.num_computed_tokens / block_size;
        if self.caches_prefixes() {
            self.attention.cache_blocks(
                &mut self.pool,
                &sequence.blocks,
                &sequence.block_hashes,
                start_block,
                full_blocks,
            );
        }
        if self.keeps_boundary_state() && sequence.num_computed_tokens.is_multiple_of(block_size) {
            let hash = sequence.block_hashes[full_blocks - 1];
            if self.shared_prefix_checkpoint
                && sequence.num_computed_tokens == sequence.shared_prefix_boundary
            {
                // The junction's state is shared, not the sequence's to replace: the
                // sequence's bookkeeping of its previous checkpoint is left as it was.
                self.keep_shared_checkpoint(hash, step, &mut sequence.state);
            } else {
                self.keep_checkpoint(hash, step, &mut sequence.state, &mut sequence.checkpoint);
            }
        }
    }

    pub(super) fn free_sequence(&mut self, sequence: &mut Sequence) {
        debug_assert_eq!(sequence.in_flight, 0);
        // Evict the tail first: every reusable prefix depends on the earliest blocks.
        for id in sequence.blocks.drain(..).rev() {
            self.pool.release(id as usize);
        }
        self.free_state(&mut sequence.state);
        sequence.num_computed_tokens = 0;
        sequence.num_cached_tokens = 0;
        sequence.steps = 0;
        sequence.checkpoint = None;
        sequence.shared_prefix_boundary = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::block_pool::hash_block_tokens;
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
        manager.free(&[1]);
        manager.free(&[0]);
        assert_eq!(manager.free_order(), vec![1, 0]);
        let mut again = BlockTable::new();
        assert!(manager.allocate_table(&mut again, 0, 4));
        assert_eq!(again, [1]);
        let mut next = BlockTable::new();
        assert!(manager.allocate_table(&mut next, 0, 4));
        assert_eq!(next, [0]);
        assert_eq!(manager.num_free_blocks(), 0);
        manager.free(&[2]);
        manager.free(&next);
        assert_eq!(manager.free_order(), vec![2, 0]);
    }

    #[test]
    fn hands_out_zeroed_state_pages_in_pairs_and_swaps_them() {
        let (mut bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &config(4), false).unwrap();
        let mut states = vec![StateBlocks::default()];
        assert_eq!(states[0].pair(0), None);
        manager.allocate_pages(&mut states).unwrap();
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
        let fresh = manager.allocate_pages(&mut states).unwrap();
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
        let (_bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &config(5), false).unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_table(&mut table, 0, 4));
        assert_eq!(table, [0]);
        let mut states = vec![StateBlocks::default()];
        manager.allocate_pages(&mut states).unwrap();
        let (read, write) = states[0].pair(0).unwrap();
        assert_eq!((read.len(), write.len()), (2, 2));
        assert_eq!(read, &[1, 2]);
        assert_eq!(write, &[3, 4]);
        assert_eq!(manager.num_free_blocks(), 0);
    }

    #[test]
    fn every_group_draws_from_the_one_pool() {
        let (_bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), small_state()], &config(3), false).unwrap();
        manager
            .allocate_pages(&mut [StateBlocks::default()])
            .unwrap();
        let mut table = BlockTable::new();
        assert!(manager.allocate_table(&mut table, 0, 4));
        assert_eq!(manager.num_free_blocks(), 0);
        assert!(!manager.allocate_table(&mut table, 8, 1));
        assert!(
            manager
                .allocate_pages(&mut [StateBlocks::default()])
                .is_none()
        );
    }

    #[test]
    fn a_page_that_cannot_be_finished_gives_its_blocks_back() {
        let (_bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &config(3), false).unwrap();
        let mut states = vec![StateBlocks::default()];
        assert!(manager.allocate_pages(&mut states).is_none());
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
        let (_, mut cache) =
            KVCacheCoordinator::new(&[kv(), small_state()], &caching(5), false).unwrap();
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
        assert!(cache.allocate_table(&mut fresh, 0, 4));
        assert_eq!(fresh, [2]);
        assert_eq!(cache.num_cached(), (2, 0));
        assert_eq!(cache.get_computed_blocks(&first), (vec![0, 1], 8, 0));
    }

    #[test]
    fn keeps_the_state_at_a_boundary_until_it_is_replaced_or_evicted() {
        let (_bytes, mut manager) =
            KVCacheCoordinator::new(&[kv(), state()], &caching(5), false).unwrap();
        let mut states = vec![StateBlocks::default()];
        manager.allocate_pages(&mut states).unwrap();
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
        manager.allocate_pages(&mut more).unwrap();
        assert_eq!(manager.num_free_blocks(), 1);
        assert!(manager.find_checkpoint(11).is_none());
        assert_eq!(manager.num_cached(), (0, 0));
        manager.free_state(&mut more);
        assert_eq!(manager.num_free_blocks(), 5);
    }

    #[test]
    fn a_replaced_checkpoint_can_only_be_retired_by_its_publisher() {
        let (_, mut cache) = KVCacheCoordinator::new(&[kv(), state()], &caching(8), false).unwrap();
        let mut a = [StateBlocks::default()];
        let mut b = [StateBlocks::default()];
        cache.allocate_pages(&mut a).unwrap();
        cache.allocate_pages(&mut b).unwrap();
        let (mut old, mut new) = (None, None);
        cache.keep_checkpoint(11, 0, &mut a, &mut old);
        cache.keep_checkpoint(11, 0, &mut b, &mut new);
        cache.keep_checkpoint(22, 1, &mut a, &mut old);
        assert_eq!(cache.num_cached(), (0, 2));
        cache.free_state(&mut a);
        cache.free_state(&mut b);
        assert_eq!(cache.num_free_blocks(), 4);
        let mut table = Vec::new();
        assert!(cache.allocate_table(&mut table, 0, 32));
        cache.free(&table);
        assert_eq!(cache.num_free_blocks(), 8);
        assert_eq!(cache.num_cached(), (0, 0));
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
        let mut states = [StateBlocks::default()];
        cache.allocate_pages(&mut states).unwrap();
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
        cache.allocate_pages(&mut more).unwrap();
        assert_eq!(cache.num_free_blocks(), 0);
        assert_eq!(cache.num_cached(), (0, 2));
        let mut last = [StateBlocks::default()];
        cache.allocate_pages(&mut last).unwrap();
        assert!(cache.find_checkpoint(22).is_none());
        assert!(cache.find_checkpoint(33).is_none());
    }

    #[test]
    fn a_failed_admission_never_acquires_the_shorter_joint_hit() {
        let (_, mut cache) =
            KVCacheCoordinator::new(&[kv(), small_state()], &caching(5), true).unwrap();
        let mut seq = Sequence::new(1, vec![1; 9], SamplingParams::default(), Rng::new(0));
        seq.set_block_size(4);
        let mut table = Vec::new();
        assert!(cache.allocate_table(&mut table, 0, 8));
        cache.cache_blocks(&table, seq.block_hashes(), 2);
        let mut state = [StateBlocks::default()];
        cache.allocate_pages(&mut state).unwrap();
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
        assert!(
            KVCacheCoordinator::new(&[kv(), state(), small_state()], &caching(8), false).is_err()
        );
    }
}
