use super::super::block_pool::{BlockHash, BlockPool, BlockTable};

/// The policy of the attention layers' cache, as vLLM v1's `FullAttentionManager`: a
/// sequence holds one block per `block_size` tokens of key/value rows until it is released,
/// and a full block is kept reusable under the hash of its tokens.
pub(super) struct FullAttentionManager {
    block_size: usize,
    enable_prefix_caching: bool,
}

impl FullAttentionManager {
    pub(super) fn new(block_size: usize, enable_prefix_caching: bool) -> Self {
        Self {
            block_size,
            enable_prefix_caching,
        }
    }

    /// Whether full key/value blocks are kept for reuse.
    pub(super) fn enable_prefix_caching(&self) -> bool {
        self.enable_prefix_caching
    }

    /// Grows a sequence's key/value table until it holds `num_computed_tokens + num_new_tokens`
    /// tokens; fails when the pool has no block left.
    pub(super) fn allocate_slots(
        &self,
        pool: &mut BlockPool,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> crate::error::Result<()> {
        let needed = (num_computed_tokens + num_new_tokens).div_ceil(self.block_size);
        let missing = needed.saturating_sub(table.len());
        if missing > pool.num_free() {
            return Err(crate::error::Error::Cache(
                "the key/value blocks are all in use".into(),
            ));
        }
        for _ in 0..missing {
            let id = pool.take("key/value")?;
            table.push(id as u32);
        }
        Ok(())
    }

    /// Whether the pool could hold `tokens` more tokens for a sequence that has read
    /// `num_computed_tokens` so far, over the `table_len` blocks it already holds.
    pub(super) fn has_slots_for(
        &self,
        pool: &BlockPool,
        table_len: usize,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        let needed = (num_computed_tokens + num_new_tokens).div_ceil(self.block_size);
        needed.saturating_sub(table_len) <= pool.num_free()
    }

    /// The longest run of a prefix's block hashes that the cache still holds, touching each
    /// block so it stays.
    pub(super) fn find_cache_hits(&self, pool: &mut BlockPool, hashes: &[BlockHash]) -> Vec<u32> {
        let mut hits = Vec::new();
        for &hash in hashes {
            let Some(id) = pool.cached_block(hash) else {
                break;
            };
            pool.touch(id);
            hits.push(id as u32);
        }
        hits
    }

    /// Keeps the full blocks of a sequence's key/value table reusable under their hashes.
    pub(super) fn cache_blocks(
        &self,
        pool: &mut BlockPool,
        table: &[u32],
        hashes: &[BlockHash],
        full_blocks: usize,
    ) {
        for i in 0..full_blocks.min(table.len()).min(hashes.len()) {
            pool.set_cached(hashes[i], table[i] as usize);
        }
    }
}
