use super::super::block_pool::BlockHash;
use super::super::block_pool::BlockPool;
use super::super::block_pool::BlockTable;

/// The policy of the attention layers' cache, as vLLM v1's `FullAttentionManager`: a full
/// block is kept reusable under the hash of its tokens.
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

    pub(super) fn enable_prefix_caching(&self) -> bool {
        self.enable_prefix_caching
    }

    /// Grows a sequence's key/value table until it holds `num_computed_tokens + num_new_tokens`
    /// tokens; `false` when the pool is short.
    pub(super) fn allocate_slots(
        &self,
        pool: &mut BlockPool,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        let needed = (num_computed_tokens + num_new_tokens).div_ceil(self.block_size);
        let missing = needed.saturating_sub(table.len());
        if missing > pool.num_free() {
            return false;
        }
        for _ in 0..missing {
            let Some(id) = pool.take() else {
                return false;
            };
            table.push(id as u32);
        }
        true
    }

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

    /// The longest run of a prefix's block hashes the cache still holds, each held one more sequence.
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
