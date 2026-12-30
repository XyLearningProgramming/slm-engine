use super::super::block_pool::BlockHash;
use super::super::block_pool::BlockPool;
use super::super::block_pool::BlockTable;

/// The policy of the attention layers' cache, as vLLM v1's `FullAttentionManager`: a full
/// block is kept reusable under the hash of its tokens.
pub(super) struct FullAttentionManager {
    block_size: usize,
}

impl FullAttentionManager {
    pub(super) fn new(block_size: usize) -> Self {
        Self { block_size }
    }

    pub(super) fn block_size(&self) -> usize {
        self.block_size
    }

    pub(super) fn find_longest_cache_hit(
        &self,
        pool: &BlockPool,
        hashes: &[BlockHash],
        max_tokens: usize,
    ) -> BlockTable {
        hashes
            .iter()
            .take(max_tokens / self.block_size)
            .map_while(|&hash| pool.cached_block(hash).map(|id| id as u32))
            .collect()
    }

    /// What the table still needs to hold `tokens` tokens.
    pub(super) fn blocks_needed(&self, table_len: usize, tokens: usize) -> usize {
        tokens.div_ceil(self.block_size).saturating_sub(table_len)
    }

    /// Grows the table by the number of blocks reserved in the pool.
    pub(super) fn allocate(&self, pool: &mut BlockPool, table: &mut BlockTable, needed: usize) {
        for _ in 0..needed {
            table.push(pool.take().expect("reserved key/value block") as u32);
        }
    }

    pub(super) fn cache_blocks(
        &self,
        pool: &mut BlockPool,
        table: &[u32],
        hashes: &[BlockHash],
        start_block: usize,
        full_blocks: usize,
    ) {
        for i in start_block..full_blocks.min(table.len()).min(hashes.len()) {
            pool.set_cached(hashes[i], table[i] as usize);
        }
    }
}
