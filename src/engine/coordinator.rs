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
    /// Whether the state at a shared-prefix junction is kept, which needs the local prefix
    /// cache; the one rule the scheduler and the manager both ask.
    shared_prefix_checkpoint: bool,
}

impl Coordinator {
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
            layout,
            groups,
            attention: FullAttentionManager::new(config.block_size),
            recurrent: RecurrentStateManager::new(),
            prefix_caching: config.enable_prefix_caching,
            store,
            shared_prefix_checkpoint: config.enable_mamba_shared_prefix_checkpoint
                && config.enable_prefix_caching,
        };
        Ok((bytes, coordinator))
    }

    /// Whether a request may start from blocks kept in this cache.
    pub(super) fn caches_prefixes(&self) -> bool {
        self.prefix_caching
    }

    /// Whether the state at a block boundary is kept, for this cache or for a store.
    pub(super) fn keeps_boundary_state(&self) -> bool {
        !self.groups.is_empty() && (self.prefix_caching || self.store)
    }

    /// Whether the state at a shared-prefix junction is kept, as vLLM's
    /// `enable_mamba_shared_prefix_checkpoint`.
    pub(super) fn shared_prefix_checkpoint(&self) -> bool {
        self.shared_prefix_checkpoint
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
        let needed = (num_computed_tokens + num_new_tokens)
            .div_ceil(self.block_size())
            .saturating_sub(table.len());
        if !self.recurrent.reserve(&mut self.pool, needed, None, &[], 0) {
            return false;
        }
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

    #[cfg(test)]
    pub(super) fn cache_blocks(&mut self, table: &[u32], hashes: &[BlockHash], full_blocks: usize) {
        self.attention
            .cache_blocks(&mut self.pool, table, hashes, 0, full_blocks);
    }

    pub(super) fn allocate_states(&mut self, states: &mut [StateBlocks]) -> Option<Vec<StatePage>> {
        let needed = self
            .groups
            .iter()
            .zip(states.iter())
            .filter(|(_, state)| state.pair(0).is_none())
            .map(|(group, _)| 2 * group.blocks_per_page)
            .sum();
        if !self.recurrent.reserve(&mut self.pool, needed, None, &[], 0) {
            return None;
        }
        Some(RecurrentStateManager::allocate_states(
            &mut self.pool,
            &self.groups,
            states,
            None,
        ))
    }

    pub(super) fn ensure_writable(
        &mut self,
        states: &mut [StateBlocks],
        step: usize,
    ) -> Option<Vec<StatePage>> {
        let needed =
            RecurrentStateManager::num_blocks_to_allocate(&self.pool, &self.groups, states, step);
        if !self
            .recurrent
            .reserve(&mut self.pool, needed, None, states, step)
        {
            return None;
        }
        Some(RecurrentStateManager::ensure_writable(
            &mut self.pool,
            &self.groups,
            states,
            step,
        ))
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

    pub(super) fn keep_shared_checkpoint(
        &mut self,
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
    ) {
        self.recurrent
            .keep_shared_checkpoint(&mut self.pool, hash, step, states);
    }

    pub(super) fn num_cached(&self) -> (usize, usize) {
        (self.pool.num_cached(), self.recurrent.num_checkpoints())
    }

    pub(super) fn free_order(&self) -> Vec<u32> {
        self.pool.free_order()
    }

    /// Only the core releases drained requests, after matching connector acknowledgements.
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

    /// A probe holds no references, so a waiting request can be retried without rollback.
    /// Reports the blocks and tokens a request resumes from, and the shared-prefix junction:
    /// the whole blocks of key/value cache it found beyond what it can resume from, because
    /// the state at that boundary does not exist yet.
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
        if !self.groups.is_empty() {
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
        let checkpoint = if external == 0 && !hits.is_empty() && !self.groups.is_empty() {
            Some(sequence.block_hashes()[hits.len() - 1])
        } else {
            None
        };
        let touched = hits
            .iter()
            .filter(|&&id| self.pool.ref_count(id) == 0)
            .count();
        let kv = sequence.tokens().div_ceil(self.block_size()) - hits.len();
        let pages: usize = self.groups.iter().map(|g| g.blocks_per_page).sum();
        let needed = touched + kv + pages * if checkpoint.is_some() { 1 } else { 2 };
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
            .resize(self.state_groups(), StateBlocks::default());
        let fresh = RecurrentStateManager::allocate_states(
            &mut self.pool,
            &self.groups,
            &mut sequence.state,
            read,
        );
        let tokens = sequence.tokens();
        sequence.blocks = hits;
        assert!(self.allocate_slots(&mut sequence.blocks, 0, tokens));
        sequence.num_computed_tokens = local + external;
        sequence.num_cached_tokens = sequence.num_computed_tokens;
        Some(fresh)
    }

    pub(super) fn prepare_step(
        &mut self,
        sequence: &mut Sequence,
        count: usize,
    ) -> Option<Vec<StatePage>> {
        if sequence.block_size == 0 {
            sequence.set_block_size(self.block_size());
        }
        let start = sequence.num_computed_tokens + sequence.tokens_ahead;
        let kv = (start + count)
            .div_ceil(self.block_size())
            .saturating_sub(sequence.blocks.len());
        let step = sequence.steps;
        let needed = kv
            + RecurrentStateManager::num_blocks_to_allocate(
                &self.pool,
                &self.groups,
                &sequence.state,
                step,
            );
        if !self
            .recurrent
            .reserve(&mut self.pool, needed, None, &sequence.state, step)
        {
            return None;
        }
        sequence
            .state
            .resize(self.state_groups(), StateBlocks::default());
        let mut fresh = RecurrentStateManager::allocate_states(
            &mut self.pool,
            &self.groups,
            &mut sequence.state,
            None,
        );
        fresh.extend(RecurrentStateManager::ensure_writable(
            &mut self.pool,
            &self.groups,
            &mut sequence.state,
            step,
        ));
        assert!(self.allocate_slots(&mut sequence.blocks, start, count));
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
                self.recurrent.keep_shared_checkpoint(
                    &mut self.pool,
                    hash,
                    step,
                    &mut sequence.state,
                );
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
