/// The storage format of the attention key/value cache. Only the kernels know how it is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheFormat {
    F16,
    /// An engine-specific group of 16 values in 10 bytes with a 16-bit scale then 16 four-bit values,
    /// value `j` in the low nibble of byte `j` and value `j + 8` in its high nibble, a value
    /// reading back as `(nibble - 8) * scale`.
    Q4,
}

impl std::str::FromStr for CacheFormat {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "q4" => Ok(Self::Q4),
            "f16" => Ok(Self::F16),
            _ => Err("expected q4 or f16"),
        }
    }
}

impl CacheFormat {
    pub(crate) fn for_head_dim(head_dim: usize) -> Self {
        if Self::Q4.checked_head_bytes(head_dim).is_some() {
            Self::Q4
        } else {
            Self::F16
        }
    }

    fn checked_head_bytes(self, head_dim: usize) -> Option<usize> {
        match self {
            Self::F16 => head_dim.checked_mul(size_of::<u16>()),
            Self::Q4 => head_dim.is_multiple_of(16).then(|| head_dim / 16 * 10),
        }
    }

    pub fn head_bytes(self, head_dim: usize) -> usize {
        self.checked_head_bytes(head_dim)
            .expect("validated cache layout")
    }
}

/// The key or value cache of one attention layer: blocks of `block_tokens` rows, one row per
/// token, of `n_kv_heads * head_dim` numbers. A pool block holds `pages_per_block` pages, one per
/// key or value of each attention layer.
#[derive(Debug, Clone, Copy)]
pub struct KvLayout {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_tokens: usize,
    pub pages_per_block: usize,
    pub format: CacheFormat,
}

impl KvLayout {
    pub(crate) fn pool_block_bytes(&self) -> Option<usize> {
        self.format
            .checked_head_bytes(self.head_dim)?
            .checked_mul(self.n_kv_heads)?
            .checked_mul(self.block_tokens)?
            .checked_mul(self.pages_per_block)?
            .checked_mul(2)
            .filter(|&bytes| bytes > 0)
    }

    pub fn row_bytes(&self) -> usize {
        self.n_kv_heads * self.format.head_bytes(self.head_dim)
    }

    pub fn block_bytes(&self) -> usize {
        self.block_tokens * self.row_bytes()
    }

    pub fn slot_offset(&self, slot: usize) -> usize {
        (slot / self.block_tokens * self.pages_per_block * self.block_tokens
            + slot % self.block_tokens)
            * self.row_bytes()
    }

    pub fn row_offset(&self, block_table: &[u32], pos: usize) -> usize {
        (block_table[pos / self.block_tokens] as usize * self.pages_per_block * self.block_tokens
            + pos % self.block_tokens)
            * self.row_bytes()
    }
}

/// Views bytes that hold 32-bit floats as those floats; the bytes must start at a multiple of four bytes.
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
