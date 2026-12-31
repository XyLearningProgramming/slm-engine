//! The scenarios the variant tests share: a small cache layout, the keys and queries that fill
//! it, and the drivers that store and read it.

use super::attention;
use super::kv_store;
use crate::kernels::CacheFormat;
use crate::kernels::KvLayout;
use crate::kernels::KvView;

pub(super) const KV_HEADS: usize = 1;
pub(super) const HEADS: usize = 2;
pub(super) const HD: usize = 4;
const BLOCK_TOKENS: usize = 2;

pub(super) fn layout() -> KvLayout {
    KvLayout {
        n_kv_heads: KV_HEADS,
        head_dim: HD,
        block_tokens: BLOCK_TOKENS,
        pages_per_block: 1,
        format: CacheFormat::F16,
    }
}

pub(super) fn table() -> Vec<u32> {
    vec![2, 0, 1]
}

pub(super) fn slab(blocks: usize) -> Vec<u8> {
    vec![0; blocks * layout().pages_per_block * layout().block_bytes()]
}

pub(super) fn keys(pos: usize) -> Vec<f32> {
    (0..KV_HEADS * HD)
        .map(|i| ((pos + 1) * 10 + i) as f32 * 0.25 - 3.0)
        .collect()
}

pub(super) fn query(pos: usize) -> Vec<f32> {
    (0..HEADS * 2 * HD)
        .map(|i| ((pos + 3) * 7 + i) as f32 * 0.5 - 4.0)
        .collect()
}

pub(super) fn store(k: &mut [u8], v: &mut [u8], tokens: usize) {
    let mut k_rows = Vec::new();
    let mut v_rows = Vec::new();
    for pos in 0..tokens {
        k_rows.extend(keys(pos));
        v_rows.extend(keys(pos + 100));
    }
    store_at(&layout(), k, v, &table(), 0, &k_rows, &v_rows);
}

pub(super) fn store_at(
    layout: &KvLayout,
    k: &mut [u8],
    v: &mut [u8],
    table: &[u32],
    first_pos: usize,
    k_rows: &[f32],
    v_rows: &[f32],
) {
    let slots: Vec<_> = (first_pos..)
        .take(k_rows.len() / (layout.n_kv_heads * layout.head_dim))
        .map(|p| {
            table[p / layout.block_tokens] as usize * layout.block_tokens + p % layout.block_tokens
        })
        .collect();
    kv_store(k, v, layout, &slots, k_rows, v_rows);
}

pub(super) fn attend(q: &[f32], k: &[u8], v: &[u8], seq_len: usize) -> Vec<f32> {
    let rows = q.len() / (HEADS * 2 * HD);
    let mut out = vec![0.0; rows * HEADS * HD];
    attention(
        &mut out,
        q,
        &KvView {
            k,
            v,
            layout: layout(),
        },
        HEADS,
        &[0, rows as u32],
        &[seq_len as u32],
        &table(),
    );
    out
}
