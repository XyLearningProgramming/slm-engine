//! The scenarios the variant tests share: a small cache layout per format, the keys and
//! queries that fill it, and the drivers that store and read it.

use super::attention;
use super::kv_store;
use crate::kernels::CacheFormat;
use crate::kernels::KvLayout;
use crate::kernels::KvView;

const KV_HEADS: usize = 1;
const HEADS: usize = 2;
const BLOCK_TOKENS: usize = 2;

/// One small scenario: its cache layout and the query heads that read it. The 16-bit one has a
/// head dimension below 16; the 4-bit one needs a multiple of 16.
pub(super) struct Scenario {
    layout: KvLayout,
    heads: usize,
}

impl Scenario {
    pub(super) fn f16() -> Self {
        Self::new(CacheFormat::F16, 4)
    }

    pub(super) fn q4() -> Self {
        Self::new(CacheFormat::Q4, 16)
    }

    fn new(format: CacheFormat, head_dim: usize) -> Self {
        Self {
            layout: KvLayout {
                n_kv_heads: KV_HEADS,
                head_dim,
                block_tokens: BLOCK_TOKENS,
                pages_per_block: 1,
                format,
            },
            heads: HEADS,
        }
    }

    pub(super) fn layout(&self) -> KvLayout {
        self.layout
    }

    pub(super) fn heads(&self) -> usize {
        self.heads
    }

    pub(super) fn table(&self) -> Vec<u32> {
        vec![2, 0, 1]
    }

    pub(super) fn slab(&self, blocks: usize) -> Vec<u8> {
        vec![0; blocks * self.layout.pages_per_block * self.layout.block_bytes()]
    }

    pub(super) fn keys(&self, pos: usize) -> Vec<f32> {
        (0..self.layout.n_kv_heads * self.layout.head_dim)
            .map(|i| ((pos + 1) * 10 + i) as f32 * 0.25 - 3.0)
            .collect()
    }

    pub(super) fn query(&self, pos: usize) -> Vec<f32> {
        (0..self.heads * 2 * self.layout.head_dim)
            .map(|i| ((pos + 3) * 7 + i) as f32 * 0.5 - 4.0)
            .collect()
    }

    pub(super) fn store(&self, k: &mut [u8], v: &mut [u8], tokens: usize) {
        let mut k_rows = Vec::new();
        let mut v_rows = Vec::new();
        for pos in 0..tokens {
            k_rows.extend(self.keys(pos));
            v_rows.extend(self.keys(pos + 100));
        }
        self.store_at(k, v, &self.table(), 0, &k_rows, &v_rows);
    }

    pub(super) fn store_at(
        &self,
        k: &mut [u8],
        v: &mut [u8],
        table: &[u32],
        first_pos: usize,
        k_rows: &[f32],
        v_rows: &[f32],
    ) {
        let slots: Vec<_> = (first_pos..)
            .take(k_rows.len() / (self.layout.n_kv_heads * self.layout.head_dim))
            .map(|p| {
                table[p / self.layout.block_tokens] as usize * self.layout.block_tokens
                    + p % self.layout.block_tokens
            })
            .collect();
        kv_store(k, v, &self.layout, &slots, k_rows, v_rows);
    }

    pub(super) fn attend(&self, q: &[f32], k: &[u8], v: &[u8], seq_len: usize) -> Vec<f32> {
        let rows = q.len() / (self.heads * 2 * self.layout.head_dim);
        let mut out = vec![0.0; rows * self.heads * self.layout.head_dim];
        attention(
            &mut out,
            q,
            &KvView {
                k,
                v,
                layout: self.layout,
            },
            self.heads,
            &[0, rows as u32],
            &[seq_len as u32],
            &self.table(),
        );
        out
    }
}

/// A deterministic pseudo-random stream, so a scenario repeats exactly.
pub(super) struct Random(u32);

impl Random {
    pub(super) fn new(seed: u32) -> Self {
        Self(seed | 1)
    }

    /// The next value in `[-1, 1)`.
    pub(super) fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

/// Fills a cache of any layout from whole token rows, the test counterpart of the runner's
/// slot mapping: token `p` goes to its table block's slot.
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn store_with(
    layout: &KvLayout,
    table: &[u32],
    k: &mut [u8],
    v: &mut [u8],
    k_rows: &[f32],
    v_rows: &[f32],
) {
    let row = layout.n_kv_heads * layout.head_dim;
    let slots: Vec<_> = (0..k_rows.len() / row)
        .map(|p| {
            table[p / layout.block_tokens] as usize * layout.block_tokens + p % layout.block_tokens
        })
        .collect();
    kv_store(k, v, layout, &slots, k_rows, v_rows);
}

/// The rows the 4-bit packing tests share: pseudo-random ones over several blocks, and the
/// shapes that decide the scale (an all-zero block, a single value, a tie for the maximum) and
/// the clamp at 15.
pub(super) fn q4_pack_rows() -> Vec<Vec<f32>> {
    let mut random = Random::new(7);
    let mut rows = vec![vec![0.0; 32], vec![0.0; 16]];
    rows[1][5] = 0.75;
    let mut tie = vec![0.0; 16];
    tie[3] = -2.5;
    tie[9] = 2.5;
    rows.push(tie);
    let mut tie_late = vec![0.25; 16];
    tie_late[2] = 3.0;
    tie_late[13] = -3.0;
    rows.push(tie_late);
    let mut clamp = vec![0.0; 16];
    clamp[0] = -1.0;
    for (j, value) in clamp.iter_mut().enumerate().skip(1) {
        *value = j as f32 / 16.0;
    }
    rows.push(clamp);
    rows.push(vec![0.5; 16]);
    let mut single = vec![8.0; 16];
    single[7] = -9.0;
    rows.push(single);
    rows.push((0..64).map(|_| random.next_f32()).collect());
    rows.push((0..128).map(|_| random.next_f32()).collect());
    rows
}
