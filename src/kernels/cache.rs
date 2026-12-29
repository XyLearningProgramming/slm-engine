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
/// token, holding that token's `n_kv_heads` values of `head_dim` numbers. A pool block holds
/// `pages_per_block` pages, one per key or value of each attention layer, so a layer's page of
/// pool block `b` is the `b * pages_per_block` page of the pool.
#[derive(Debug, Clone, Copy)]
pub struct KvLayout {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_tokens: usize,
    pub pages_per_block: usize,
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
        (block_table[pos / self.block_tokens] as usize * self.pages_per_block * self.block_tokens
            + pos % self.block_tokens)
            * self.row_bytes()
    }
}

/// Views bytes that hold 32-bit floats as those floats. The bytes must start at a multiple of
/// four bytes, as every part of a cache block does.
pub fn as_f32(bytes: &mut [u8]) -> &mut [f32] {
    assert_eq!(bytes.len() % 4, 0, "a float view needs whole floats");
    assert_eq!(
        bytes.as_ptr() as usize % 4,
        0,
        "floats must be aligned to four bytes"
    );
    // SAFETY: `f32` has the same layout as four bytes, and the slice is aligned and sized.
    unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len() / 4) }
}

/// The key and value cache of one attention layer, as one sequence reads it.
#[derive(Debug, Clone, Copy)]
pub struct KvView<'a> {
    pub k: &'a [u8],
    pub v: &'a [u8],
    pub layout: KvLayout,
}
