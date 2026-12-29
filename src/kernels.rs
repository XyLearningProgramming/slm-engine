mod scalar;

/// The storage format of the attention key/value cache. Only the kernels know how it is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheFormat {
    F16,
}

impl CacheFormat {
    pub const fn bytes_per_value(self) -> usize {
        match self {
            Self::F16 => 2,
        }
    }
}

/// The key or the value cache of one attention layer: blocks of `block_tokens` rows, one row per
/// token, holding that token's `n_kv_heads` values of `head_dim` numbers.
#[derive(Debug, Clone, Copy)]
pub struct KvLayout {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_tokens: usize,
    pub format: CacheFormat,
}

impl KvLayout {
    pub fn row_bytes(&self) -> usize {
        self.n_kv_heads * self.head_dim * self.format.bytes_per_value()
    }

    pub fn block_bytes(&self) -> usize {
        self.block_tokens * self.row_bytes()
    }

    /// Where the row of position `pos` starts in a sequence's cache with this block table.
    pub fn row_offset(&self, block_table: &[u32], pos: usize) -> usize {
        (block_table[pos / self.block_tokens] as usize * self.block_tokens
            + pos % self.block_tokens)
            * self.row_bytes()
    }
}

/// The key and value cache of one attention layer, as one sequence reads it.
#[derive(Debug, Clone, Copy)]
pub struct KvView<'a> {
    pub k: &'a [u8],
    pub v: &'a [u8],
    pub layout: KvLayout,
}

pub use scalar::{
    attention, dequantize, dot_f32, kv_store, l2_norm, matmul, rms_norm, sigmoid, silu, softplus,
};
