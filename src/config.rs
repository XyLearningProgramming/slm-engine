use crate::kernels::CacheFormat;

/// Settings of the engine; a model's own settings come from its GGUF file.
#[derive(Debug, Clone)]
pub struct Config {
    /// The most tokens one step reads, over all sequences.
    pub max_num_batched_tokens: usize,
    /// The most sequences that hold cache blocks at once.
    pub max_sequences: usize,
    /// Tokens per key/value block; a block is also the unit of prefix reuse.
    pub block_tokens: usize,
    /// Key/value blocks in the pool, for all sequences together.
    pub kv_blocks: usize,
    /// The storage format of the key/value cache.
    pub cache_format: CacheFormat,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_num_batched_tokens: 8,
            max_sequences: 4,
            block_tokens: 16,
            kv_blocks: 128,
            cache_format: CacheFormat::F16,
        }
    }
}
