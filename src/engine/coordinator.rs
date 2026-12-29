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

/// What one group of a model's layers keeps in the cache, and how a sequence uses it. Every
/// group's blocks come from the one cache pool, and a pool block is one key/value page wide, so
/// whatever it holds has that many bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSpec {
    /// Key/value rows for the model's attention layers, one row per token. A sequence holds a
    /// block per `block_size` tokens until it is released, and a full block is reusable by a
    /// later sequence with the same tokens.
    FullAttention {
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
    },
    /// The recurrent state of one group of the model's delta-net layers. A sequence holds two
    /// state pages per group and each step reads one and writes the other, so the state from
    /// before the step stays in the page that was read; a page is reusable only at a block
    /// boundary, together with the key/value blocks of the same tokens. A page spans as many
    /// pool blocks as the state needs.
    RecurrentState {
        layers: usize,
        bytes_per_sequence: usize,
    },
}

/// The cache policy over the block pool, as vLLM v1's `KVCacheCoordinator`: one manager per
/// kind of cache group, the attention layers' key/value blocks and the recurrent state groups,
/// which share the pool. Everything here is metadata; the bytes stay with the model runner.
pub(super) struct Coordinator {
    pool: BlockPool,
    layout: KvLayout,
    groups: Vec<StateGroup>,
    attention: FullAttentionManager,
    recurrent: RecurrentStateManager,
    /// Whether a finished step keeps the state it wrote at a block boundary for a connector to
    /// store, even where the local cache does not reuse prefixes.
    keep_state: bool,
}

impl Coordinator {
    /// Builds the coordinator over a pool of `config.num_blocks` blocks and the cache bytes
    /// the model runner keeps.
    pub(super) fn new(specs: &[CacheSpec], config: &CacheConfig) -> Result<(KVBytes, Self)> {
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
            attention: FullAttentionManager::new(config.block_size, config.enable_prefix_caching),
            recurrent: RecurrentStateManager::new(),
            keep_state: false,
        };
        Ok((bytes, coordinator))
    }

    /// Whether full key/value blocks and the state at block boundaries are kept for reuse.
    pub(super) fn enable_prefix_caching(&self) -> bool {
        self.attention.enable_prefix_caching()
    }

    /// The number of state groups, one per `RecurrentState` spec.
    pub(super) fn state_groups(&self) -> usize {
        self.groups.len()
    }

    /// The page size when there are `groups` state groups, zero when there are none.
    pub(super) fn blocks_per_page_of(&self, groups: usize) -> usize {
        groups
            .checked_sub(1)
            .map_or(0, |g| self.groups[g].blocks_per_page)
    }

    /// Tokens of key/value rows in one block.
    pub(super) fn block_size(&self) -> usize {
        self.layout.block_tokens
    }

    /// Grows a sequence's key/value table until it holds `num_computed_tokens + num_new_tokens`
    /// tokens; `false` when the pool is short.
    pub(super) fn allocate_slots(
        &mut self,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        self.attention
            .allocate_slots(&mut self.pool, table, num_computed_tokens, num_new_tokens)
    }

    /// Whether the pool could hold `tokens` more tokens for a sequence that has read
    /// `num_computed_tokens` so far, over the `table_len` blocks it already holds.
    pub(super) fn has_slots_for(
        &self,
        table_len: usize,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        self.attention
            .has_slots_for(&self.pool, table_len, num_computed_tokens, num_new_tokens)
    }

    /// Releases the blocks of a key/value table.
    pub(super) fn free(&mut self, table: &[u32]) {
        for &id in table {
            self.pool.release(id as usize);
        }
    }

    /// How many blocks are free, including cached ones that can be reused.
    pub(super) fn num_free_blocks(&self) -> usize {
        self.pool.num_free()
    }

    /// The longest run of a prefix's block hashes that the cache still holds, touching each
    /// block so it stays.
    pub(super) fn find_cache_hits(&mut self, hashes: &[BlockHash]) -> Vec<u32> {
        self.attention.find_cache_hits(&mut self.pool, hashes)
    }

    /// Keeps the full blocks of a sequence's key/value table reusable under their hashes.
    pub(super) fn cache_blocks(&mut self, table: &[u32], hashes: &[BlockHash], full_blocks: usize) {
        self.attention
            .cache_blocks(&mut self.pool, table, hashes, full_blocks);
    }

    /// Hands out the two live state pages of every group; the returned pages are fresh and
    /// the runner zeroes them.
    pub(super) fn allocate_states(&mut self, states: &mut [StateBlocks]) -> Option<Vec<StatePage>> {
        self.recurrent
            .allocate_states(&mut self.pool, &self.groups, states)
    }

    /// Swaps a kept state page for a fresh one before it would be written; the runner zeroes
    /// the returned pages.
    pub(super) fn ensure_writable(
        &mut self,
        states: &mut [StateBlocks],
        step: usize,
    ) -> Option<Vec<StatePage>> {
        self.recurrent
            .ensure_writable(&mut self.pool, &self.groups, states, step)
    }

    /// Releases the live state pages of every group.
    pub(super) fn free_state(&mut self, states: &mut [StateBlocks]) {
        RecurrentStateManager::free_state(&mut self.pool, states);
    }

    /// The kept state pages for a block boundary, held by one more sequence.
    pub(super) fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        self.recurrent.find_checkpoint(&mut self.pool, hash)
    }

    /// Keeps the state pages a sequence wrote this step for the block boundary named by
    /// `hash`, replacing the boundary the sequence kept before.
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

    /// How many key/value blocks and how many state boundaries are kept for reuse.
    pub(super) fn num_cached(&self) -> (usize, usize) {
        (self.pool.num_cached(), self.recurrent.num_checkpoints())
    }

    /// The free blocks in the order they are handed out next.
    pub(super) fn free_order(&self) -> Vec<u32> {
        self.pool.free_order()
    }

    /// Books a batch that came back: each of its entries has run its step, so its tokens are
    /// computed, and with prefix caching its full key/value blocks are kept and, where its
    /// step ended at a block boundary, the state it wrote. An entry in `dropped` did not run.
    /// Returns the sequences that finished earlier and now hold no step in flight, so their
    /// blocks are released here.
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
                if self.enable_prefix_caching() || self.keep_state {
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

    /// Restores what the cache holds for a sequence's prefix, as vLLM v1's
    /// `get_computed_blocks`: the longest run of block hashes for which the cache holds both the
    /// key/value blocks and the kept state pages of every recurrent group at that boundary,
    /// since the delta layers cannot reuse key/value blocks without the state there. The
    /// sequence takes those blocks and pages over and starts with that many tokens read.
    /// Returns the fresh state pages handed out beside them, which the runner zeroes.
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

    /// Keeps what a finished step allows another sequence to reuse: the key/value blocks that
    /// are now full, and the state the step wrote when it ended at a block boundary.
    fn keep(&mut self, sequence: &mut Sequence, step: usize) {
        let block_size = self.block_size();
        let full_blocks = sequence.num_computed_tokens / block_size;
        let reuse = self.attention.enable_prefix_caching();
        if reuse {
            self.cache_blocks(&sequence.blocks, &sequence.block_hashes, full_blocks);
        }
        if (reuse || self.keep_state) && sequence.num_computed_tokens.is_multiple_of(block_size) {
            let hash = sequence.block_hashes[full_blocks - 1];
            self.keep_checkpoint(hash, step, &mut sequence.state, &mut sequence.checkpoint);
        }
    }

    /// Sets whether a finished step keeps its boundary state for a connector to store.
    pub(super) fn set_keep_state(&mut self, keep: bool) {
        self.keep_state = keep;
    }

    /// Releases everything a sequence holds, so it starts over when it is scheduled again.
    pub(super) fn free_sequence(&mut self, sequence: &mut Sequence) {
        self.free(&sequence.blocks);
        self.free_state(&mut sequence.state);
        sequence.blocks.clear();
        sequence.num_computed_tokens = 0;
    }
}
