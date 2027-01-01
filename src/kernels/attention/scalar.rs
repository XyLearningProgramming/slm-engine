use crate::kernels::CacheFormat;
#[cfg(target_arch = "x86_64")]
use crate::kernels::Isa;
use crate::kernels::KvLayout;
use crate::kernels::KvView;
use crate::kernels::for_pieces;
use crate::kernels::isa;
use crate::kernels::pieces;
use crate::kernels::sigmoid;
use half::f16;
use std::cell::RefCell;

thread_local! {
    /// One scratch per thread, grown once to the largest head dimension and kept for the
    /// thread's life: every piece borrows it instead of allocating, and each `attend` fills
    /// both halves before reading them.
    static WORK: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// One storage format of the key/value cache: how a token's keys and values are packed and read back.
trait CacheValues {
    fn pack(dst: &mut [u8], src: &[f32]);
    #[allow(clippy::too_many_arguments)]
    fn attend(
        out: &mut [f32],
        q: &[f32],
        cache: &KvView,
        kv: usize,
        block_table: &[u32],
        end: usize,
        scale: f32,
        work: &mut [f32],
    );
}

struct F16;

impl CacheValues for F16 {
    fn pack(dst: &mut [u8], src: &[f32]) {
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::pack_f16(dst, src) }
            }
            _ => pack_f16(dst, src),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        out: &mut [f32],
        q: &[f32],
        cache: &KvView,
        kv: usize,
        block_table: &[u32],
        end: usize,
        scale: f32,
        work: &mut [f32],
    ) {
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::attend_f16(out, q, cache, kv, block_table, end, scale, work) }
            }
            _ => attend_f16(out, q, cache, kv, block_table, end, scale, work),
        }
    }
}

struct Q4;

impl CacheValues for Q4 {
    fn pack(dst: &mut [u8], src: &[f32]) {
        assert!(
            src.len().is_multiple_of(16),
            "the 4-bit format packs whole blocks of 16 values"
        );
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::pack_q4(dst, src) }
            }
            _ => pack_q4(dst, src),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        out: &mut [f32],
        q: &[f32],
        cache: &KvView,
        kv: usize,
        block_table: &[u32],
        end: usize,
        scale: f32,
        work: &mut [f32],
    ) {
        assert!(
            cache.layout.head_dim.is_multiple_of(16),
            "the 4-bit format needs a head dimension that is a multiple of 16"
        );
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe {
                    if out.len() == 4 * cache.layout.head_dim {
                        super::avx2::attend_q4::<4>(
                            out,
                            q,
                            cache,
                            kv,
                            block_table,
                            end,
                            scale,
                            work,
                        )
                    } else {
                        super::avx2::attend_q4::<1>(
                            out,
                            q,
                            cache,
                            kv,
                            block_table,
                            end,
                            scale,
                            work,
                        )
                    }
                }
            }
            _ => attend_q4(out, q, cache, kv, block_table, end, scale, work),
        }
    }
}

pub(super) fn pack_f16(dst: &mut [u8], src: &[f32]) {
    for (bytes, &value) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
        bytes.copy_from_slice(&f16::from_f32(value).to_le_bytes());
    }
}

pub(super) fn value(bytes: &[u8], i: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])).to_f32()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attend_f16(
    out: &mut [f32],
    q: &[f32],
    cache: &KvView,
    kv: usize,
    block_table: &[u32],
    end: usize,
    scale: f32,
    work: &mut [f32],
) {
    let hd = cache.layout.head_dim;
    let (query, gate) = q.split_at(hd);
    let (vkq, rounded) = work.split_at_mut(hd);
    for (r, &value) in rounded.iter_mut().zip(query) {
        *r = f16::from_f32(value).to_f32();
    }
    vkq.fill(0.0);
    let head_bytes = cache.layout.format.head_bytes(hd);
    let mut m = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    for t in 0..=end {
        let offset = cache.layout.row_offset(block_table, t) + kv * head_bytes;
        let keys = &cache.k[offset..][..head_bytes];
        let mut dot = 0.0f64;
        for (i, &r) in rounded.iter().enumerate() {
            dot += f64::from(value(keys, i) * r);
        }
        let score = dot as f32 * scale;
        let (ms, vs);
        if score > m {
            let old = m;
            m = score;
            ms = (old - m).exp();
            vs = 1.0;
            for value in vkq.iter_mut() {
                *value *= ms;
            }
        } else {
            ms = 1.0;
            vs = (score - m).exp();
        }
        let values = &cache.v[offset..][..head_bytes];
        for (i, acc) in vkq.iter_mut().enumerate() {
            *acc += value(values, i) * vs;
        }
        sum = sum * ms + vs;
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for i in 0..hd {
        out[i] = vkq[i] * inv * sigmoid(gate[i]);
    }
}

/// Uses the rounding of llama.cpp's `quantize_row_q4_0_ref` in groups of 16. The scale is the
/// signed maximum over -8, and value `j` and value `j + 8` share byte `j`.
pub(super) fn pack_q4(dst: &mut [u8], src: &[f32]) {
    let blocks = src.len() / 16;
    for b in 0..blocks.min(dst.len() / 10) {
        let values = &src[b * 16..][..16];
        let block = &mut dst[b * 10..][..10];
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &value in values {
            if amax < value.abs() {
                amax = value.abs();
                max = value;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        block[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..8 {
            let x0 = values[j] * id + 8.5;
            let x1 = values[j + 8] * id + 8.5;
            let low = x0.trunc().min(15.0) as u8;
            let high = x1.trunc().min(15.0) as u8;
            block[2 + j] = low | (high << 4);
        }
    }
}

fn dequant_block(bytes: &[u8], values: &mut [f32]) {
    let d = f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32();
    for j in 0..8 {
        let byte = bytes[2 + j];
        values[j] = ((byte & 0x0F) as f32 - 8.0) * d;
        values[j + 8] = ((byte >> 4) as f32 - 8.0) * d;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attend_q4(
    out: &mut [f32],
    q: &[f32],
    cache: &KvView,
    kv: usize,
    block_table: &[u32],
    end: usize,
    scale: f32,
    work: &mut [f32],
) {
    let hd = cache.layout.head_dim;
    let (query, gate) = q.split_at(hd);
    let (vkq, rounded) = work.split_at_mut(hd);
    for (r, &value) in rounded.iter_mut().zip(query) {
        *r = f16::from_f32(value).to_f32();
    }
    vkq.fill(0.0);
    let head_bytes = cache.layout.format.head_bytes(hd);
    let mut m = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    let mut block = [0.0f32; 16];
    for t in 0..=end {
        let offset = cache.layout.row_offset(block_table, t) + kv * head_bytes;
        let keys = &cache.k[offset..][..head_bytes];
        let mut dot = 0.0f64;
        for b in 0..hd / 16 {
            dequant_block(&keys[b * 10..][..10], &mut block);
            for (key, &r) in block.iter().zip(&rounded[b * 16..]) {
                dot += f64::from(key * r);
            }
        }
        let score = dot as f32 * scale;
        let (ms, vs);
        if score > m {
            let old = m;
            m = score;
            ms = (old - m).exp();
            vs = 1.0;
            for value in vkq.iter_mut() {
                *value *= ms;
            }
        } else {
            ms = 1.0;
            vs = (score - m).exp();
        }
        let values = &cache.v[offset..][..head_bytes];
        for b in 0..hd / 16 {
            dequant_block(&values[b * 10..][..10], &mut block);
            for (value, acc) in block.iter().zip(&mut vkq[b * 16..]) {
                *acc += value * vs;
            }
        }
        sum = sum * ms + vs;
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for i in 0..hd {
        out[i] = vkq[i] * inv * sigmoid(gate[i]);
    }
}

pub fn kv_store(
    k: &mut [u8],
    v: &mut [u8],
    layout: &KvLayout,
    slot_mapping: &[usize],
    k_rows: &[f32],
    v_rows: &[f32],
) {
    let row = layout.n_kv_heads * layout.head_dim;
    let tokens = k_rows.len() / row;
    assert_eq!(k_rows.len(), tokens * row, "the key rows are not whole");
    assert_eq!(v_rows.len(), k_rows.len(), "the key and value rows differ");
    let bytes = layout.row_bytes();
    assert_eq!(slot_mapping.len(), tokens);
    for (t, &slot) in slot_mapping.iter().enumerate() {
        let offset = layout.slot_offset(slot);
        match layout.format {
            CacheFormat::F16 => {
                F16::pack(&mut k[offset..][..bytes], &k_rows[t * row..][..row]);
                F16::pack(&mut v[offset..][..bytes], &v_rows[t * row..][..row]);
            }
            CacheFormat::Q4 => {
                Q4::pack(&mut k[offset..][..bytes], &k_rows[t * row..][..row]);
                Q4::pack(&mut v[offset..][..bytes], &v_rows[t * row..][..row]);
            }
        }
    }
}

pub fn attention(
    out: &mut [f32],
    q: &[f32],
    cache: &KvView,
    n_heads: usize,
    query_start_loc: &[u32],
    seq_lens: &[u32],
    block_tables: &[u32],
) {
    let hd = cache.layout.head_dim;
    assert_eq!(query_start_loc.len(), seq_lens.len() + 1);
    let tokens = query_start_loc[seq_lens.len()] as usize;
    assert_eq!(out.len(), tokens * n_heads * hd);
    assert_eq!(q.len(), 2 * out.len());
    if tokens == 0 {
        return;
    }
    let stride = block_tables.len() / seq_lens.len();
    let group = n_heads / cache.layout.n_kv_heads;
    assert_eq!(
        group * cache.layout.n_kv_heads,
        n_heads,
        "{n_heads} query heads do not divide evenly over {} key/value heads",
        cache.layout.n_kv_heads
    );
    let scale = 1.0 / (hd as f32).sqrt();
    // Share each Q4 unpack across the four query heads of a KV head. Decode keeps the
    // finer head split so a single token can still occupy every worker.
    let together = if tokens >= 4
        && group == 4
        && cache.layout.format == CacheFormat::Q4
        && matches!(isa(), crate::kernels::Isa::Avx2)
    {
        4
    } else {
        1
    };
    let width = together * hd;
    let blocks = tokens * (n_heads / together);
    let mut by = pieces(blocks, 1);
    // A fresh prompt's last query reads the whole chunk. Let earlier pieces take more work.
    if tokens >= 32 && by > 1 {
        by = by.max(crate::kernels::count() * 8);
    }
    for_pieces(by, blocks, width, out, |_, start, end, span| {
        WORK.with_borrow_mut(|scratch| {
            if scratch.len() < 2 * width {
                scratch.resize(2 * width, 0.0);
            }
            let work = &mut scratch[..2 * width];
            for block in start..end {
                let (i, h) = (block * together / n_heads, block * together % n_heads);
                let b = query_start_loc.partition_point(|&start| start as usize <= i) - 1;
                let end = seq_lens[b] as usize - (query_start_loc[b + 1] as usize - i);
                let block_table = &block_tables[b * stride..][..stride];
                let row = block * width;
                let output = &mut span[(block - start) * width..][..width];
                match cache.layout.format {
                    CacheFormat::F16 => F16::attend(
                        output,
                        &q[row * 2..row * 2 + 2 * width],
                        cache,
                        h / group,
                        block_table,
                        end,
                        scale,
                        work,
                    ),
                    CacheFormat::Q4 => Q4::attend(
                        output,
                        &q[row * 2..row * 2 + 2 * width],
                        cache,
                        h / group,
                        block_table,
                        end,
                        scale,
                        work,
                    ),
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::super::scenarios;
    use super::*;

    #[test]
    fn packs_rows_as_f16() {
        let s = scenarios::Scenario::f16();
        let mut k = s.slab(3);
        let mut v = s.slab(3);
        let row = vec![0.5, -0.25, 2.0, 1.0];
        s.store_at(&mut k, &mut v, &s.table(), 3, &row, &row);
        let expected: Vec<u8> = row
            .iter()
            .flat_map(|&x| f16::from_f32(x).to_le_bytes())
            .collect();
        let offset = s.layout().row_offset(&s.table(), 3);
        assert_eq!(&k[offset..][..8], &expected[..]);
        assert_eq!(&v[offset..][..8], &expected[..]);
    }

    #[test]
    fn a_chunk_equals_the_same_tokens_one_at_a_time() {
        let s = scenarios::Scenario::f16();
        let mut k = s.slab(3);
        let mut v = s.slab(3);
        s.store(&mut k, &mut v, 6);
        let mut chunk = s.query(4);
        chunk.extend(s.query(5));
        let together = s.attend(&chunk, &k, &v, 6);
        let mut apart = s.attend(&s.query(4), &k, &v, 5);
        apart.extend(s.attend(&s.query(5), &k, &v, 6));
        assert_eq!(together, apart);
    }

    #[test]
    fn a_chunk_reads_no_position_after_its_own() {
        let s = scenarios::Scenario::f16();
        let mut k = s.slab(3);
        let mut v = s.slab(3);
        s.store(&mut k, &mut v, 6);
        let mut chunk = s.query(2);
        chunk.extend(s.query(3));
        let before = s.attend(&chunk, &k, &v, 4);
        let mut k_rows = Vec::new();
        let mut v_rows = Vec::new();
        for pos in 4..6 {
            k_rows.extend(s.keys(pos + 7));
            v_rows.extend(s.keys(pos + 70));
        }
        s.store_at(&mut k, &mut v, &s.table(), 4, &k_rows, &v_rows);
        assert_eq!(before, s.attend(&chunk, &k, &v, 4));
    }

    #[test]
    fn matches_a_hand_computed_softmax() {
        let s = scenarios::Scenario::f16();
        let hd = s.layout().head_dim;
        let heads = s.heads();
        let mut k = s.slab(3);
        let mut v = s.slab(3);
        s.store(&mut k, &mut v, 4);
        let q = s.query(3);
        let got = s.attend(&q, &k, &v, 4);
        let scale = 1.0 / (hd as f64).sqrt();
        for h in 0..heads {
            let query: Vec<f64> = (0..hd)
                .map(|i| f16::from_f32(q[h * 2 * hd + i]).to_f32() as f64)
                .collect();
            let scores: Vec<f64> = (0..4)
                .map(|pos| {
                    s.keys(pos)
                        .iter()
                        .zip(&query)
                        .map(|(&k, &q)| f64::from(k * q as f32))
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            let gate: Vec<f64> = (0..hd)
                .map(|i| 1.0 / (1.0 + (-(q[h * 2 * hd + hd + i] as f64)).exp()))
                .collect();
            for i in 0..hd {
                let mut expected = 0.0;
                for (pos, &weight) in weights.iter().enumerate() {
                    let v = f16::from_f32(s.keys(pos + 100)[i]).to_f32() as f64;
                    expected += weight / total * v;
                }
                expected *= gate[i];
                let delta = (expected - got[h * hd + i] as f64).abs();
                assert!(delta < 1e-5, "head {h}, value {i}: {delta}");
            }
        }
    }

    #[test]
    fn packed_queries_with_shared_prefix_and_distinct_tails_match_separate_calls() {
        let s = scenarios::Scenario::f16();
        let heads = s.heads();
        let hd = s.layout().head_dim;
        let mut k = s.slab(4);
        let mut v = s.slab(4);
        s.store(&mut k, &mut v, 6);
        let tail = [2, 3, 0];
        s.store_at(&mut k, &mut v, &tail, 2, &s.keys(40), &s.keys(80));
        let cache = KvView {
            k: &k,
            v: &v,
            layout: s.layout(),
        };
        let mut queries = s.query(4);
        queries.extend(s.query(5));
        queries.extend(s.query(2));
        let mut separate = s.attend(&queries[..2 * heads * 2 * hd], &k, &v, 6);
        let mut last = vec![0.0; heads * hd];
        attention(&mut last, &s.query(2), &cache, heads, &[0, 1], &[3], &tail);
        separate.extend(last);
        let mut tables = s.table();
        tables.extend(tail);
        let mut packed = vec![0.0; separate.len()];
        for threads in [1, 2] {
            crate::kernels::ThreadPool::new(threads)
                .unwrap()
                .install(|| {
                    attention(
                        &mut packed,
                        &queries,
                        &cache,
                        heads,
                        &[0, 2, 3],
                        &[6, 3],
                        &tables,
                    );
                });
            assert_eq!(packed, separate);
        }
    }

    #[test]
    fn uneven_costs_give_the_same_output_for_any_thread_count() {
        let layout = KvLayout {
            n_kv_heads: 4,
            head_dim: 128,
            block_tokens: 16,
            pages_per_block: 1,
            format: CacheFormat::F16,
        };
        let heads = 16;
        let stored = 100;
        let table: Vec<u32> = (0..8).collect();
        let mut k = vec![0u8; 8 * layout.block_bytes()];
        let mut v = vec![0u8; 8 * layout.block_bytes()];
        let row = layout.n_kv_heads * layout.head_dim;
        let mut random = scenarios::Random::new(0x5eed);
        let mut k_rows = Vec::with_capacity(stored * row);
        let mut v_rows = Vec::with_capacity(stored * row);
        for _ in 0..stored {
            k_rows.extend((0..row).map(|_| random.next_f32()));
            v_rows.extend((0..row).map(|_| random.next_f32()));
        }
        let slots: Vec<_> = (0..stored)
            .map(|p| {
                table[p / layout.block_tokens] as usize * layout.block_tokens
                    + p % layout.block_tokens
            })
            .collect();
        kv_store(&mut k, &mut v, &layout, &slots, &k_rows, &v_rows);
        // A chunk of 64 query tokens over 100 positions: 1,024 units whose costs grow with the
        // token's position, the last token reading more than twice what the first one does.
        let tokens = 64;
        let q: Vec<f32> = (0..tokens * heads * 2 * layout.head_dim)
            .map(|_| random.next_f32())
            .collect();
        let cache = KvView {
            k: &k,
            v: &v,
            layout,
        };
        let mut expected = Vec::new();
        for threads in [1, 2, 3, 4, 10] {
            let mut out = vec![0.0f32; tokens * heads * layout.head_dim];
            crate::kernels::ThreadPool::new(threads)
                .unwrap()
                .install(|| {
                    attention(
                        &mut out,
                        &q,
                        &cache,
                        heads,
                        &[0, tokens as u32],
                        &[stored as u32],
                        &table,
                    );
                });
            if expected.is_empty() {
                expected = out;
            } else {
                assert_eq!(out, expected, "{threads} threads");
            }
        }
    }

    #[test]
    fn q4_packs_rows_as_the_reference_does() {
        for row in scenarios::q4_pack_rows() {
            let mut packed = vec![0u8; row.len() / 16 * 10];
            pack_q4(&mut packed, &row);
            let mut expected = vec![0u8; packed.len()];
            for (b, values) in row.chunks(16).enumerate() {
                let mut amax = 0.0f32;
                let mut max = 0.0f32;
                for &value in values {
                    let magnitude = value.abs();
                    if amax < magnitude {
                        amax = magnitude;
                        max = value;
                    }
                }
                let d = max / -8.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                expected[b * 10..][..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                for j in 0..8 {
                    let x0 = values[j] * id + 8.5;
                    let x1 = values[j + 8] * id + 8.5;
                    let low = x0.trunc().min(15.0) as u8;
                    let high = x1.trunc().min(15.0) as u8;
                    expected[b * 10 + 2 + j] = low | (high << 4);
                }
            }
            assert_eq!(packed, expected, "row of {} values", row.len());
        }
    }

    #[test]
    fn q4_attention_matches_a_reference() {
        let s = scenarios::Scenario::q4();
        let hd = s.layout().head_dim;
        let heads = s.heads();
        let mut k = s.slab(3);
        let mut v = s.slab(3);
        s.store(&mut k, &mut v, 6);
        let q = s.query(3);
        let got = s.attend(&q, &k, &v, 6);

        // The reference: dequantize every cached position with the packing text, then a plain
        // softmax over the rounded query.
        let dequant = |rows: &[u8], pos: usize| -> Vec<f32> {
            let offset = s.layout().row_offset(&s.table(), pos);
            let bytes = &rows[offset..][..s.layout().row_bytes()];
            let mut values = Vec::with_capacity(hd);
            for block in bytes.chunks(10) {
                let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                for j in 0..8 {
                    values.push(((block[2 + j] & 0x0F) as f32 - 8.0) * d);
                    values.push(((block[2 + j] >> 4) as f32 - 8.0) * d);
                }
            }
            values
        };
        let scale = 1.0 / (hd as f64).sqrt();
        for h in 0..heads {
            let query: Vec<f64> = (0..hd)
                .map(|i| f16::from_f32(q[h * 2 * hd + i]).to_f32() as f64)
                .collect();
            let scores: Vec<f64> = (0..6)
                .map(|pos| {
                    dequant(&k, pos)
                        .iter()
                        .zip(&query)
                        .map(|(&key, &r)| f64::from(key * r as f32))
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            let gate: Vec<f64> = (0..hd)
                .map(|i| 1.0 / (1.0 + (-(q[h * 2 * hd + hd + i] as f64)).exp()))
                .collect();
            for i in 0..hd {
                let mut expected = 0.0;
                for (pos, &weight) in weights.iter().enumerate() {
                    let value = dequant(&v, pos)[i] as f64;
                    expected += weight / total * value;
                }
                expected *= gate[i];
                let delta = (expected - got[h * hd + i] as f64).abs();
                assert!(delta < 1e-4, "head {h}, value {i}: {delta}");
            }
        }
    }
}
