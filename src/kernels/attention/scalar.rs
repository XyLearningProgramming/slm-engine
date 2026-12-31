use crate::kernels::CacheFormat;
#[cfg(target_arch = "x86_64")]
use crate::kernels::Isa;
use crate::kernels::KvLayout;
use crate::kernels::KvView;
use crate::kernels::count;
use crate::kernels::for_pieces;
use crate::kernels::isa;
use crate::kernels::sigmoid;
use half::f16;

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
    // One head of one query token is a piece: each piece writes its own span of the output and
    // works in its own buffer.
    let blocks = tokens * n_heads;
    for_pieces(count(), blocks, hd, out, |_, start, end, span| {
        let mut work = vec![0.0f32; 2 * hd];
        for block in start..end {
            let (i, h) = (block / n_heads, block % n_heads);
            let b = query_start_loc.partition_point(|&start| start as usize <= i) - 1;
            let end = seq_lens[b] as usize - (query_start_loc[b + 1] as usize - i);
            let block_table = &block_tables[b * stride..][..stride];
            let row = block * hd;
            let output = &mut span[(block - start) * hd..][..hd];
            match cache.layout.format {
                CacheFormat::F16 => F16::attend(
                    output,
                    &q[row * 2..row * 2 + 2 * hd],
                    cache,
                    h / group,
                    block_table,
                    end,
                    scale,
                    &mut work,
                ),
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::super::scenarios::*;
    use super::*;

    #[test]
    fn packs_rows_as_f16() {
        let mut k = slab(3);
        let mut v = slab(3);
        let row = vec![0.5, -0.25, 2.0, 1.0];
        store_at(&layout(), &mut k, &mut v, &table(), 3, &row, &row);
        let expected: Vec<u8> = row
            .iter()
            .flat_map(|&x| f16::from_f32(x).to_le_bytes())
            .collect();
        let offset = layout().row_offset(&table(), 3);
        assert_eq!(&k[offset..][..8], &expected[..]);
        assert_eq!(&v[offset..][..8], &expected[..]);
    }

    #[test]
    fn a_chunk_equals_the_same_tokens_one_at_a_time() {
        let mut k = slab(3);
        let mut v = slab(3);
        store(&mut k, &mut v, 6);
        let mut chunk = query(4);
        chunk.extend(query(5));
        let together = attend(&chunk, &k, &v, 6);
        let mut apart = attend(&query(4), &k, &v, 5);
        apart.extend(attend(&query(5), &k, &v, 6));
        assert_eq!(together, apart);
    }

    #[test]
    fn a_chunk_reads_no_position_after_its_own() {
        let mut k = slab(3);
        let mut v = slab(3);
        store(&mut k, &mut v, 6);
        let mut chunk = query(2);
        chunk.extend(query(3));
        let before = attend(&chunk, &k, &v, 4);
        let mut k_rows = Vec::new();
        let mut v_rows = Vec::new();
        for pos in 4..6 {
            k_rows.extend(keys(pos + 7));
            v_rows.extend(keys(pos + 70));
        }
        store_at(&layout(), &mut k, &mut v, &table(), 4, &k_rows, &v_rows);
        assert_eq!(before, attend(&chunk, &k, &v, 4));
    }

    #[test]
    fn matches_a_hand_computed_softmax() {
        let mut k = slab(3);
        let mut v = slab(3);
        store(&mut k, &mut v, 4);
        let q = query(3);
        let got = attend(&q, &k, &v, 4);
        let scale = 1.0 / (HD as f64).sqrt();
        for h in 0..HEADS {
            let query: Vec<f64> = (0..HD)
                .map(|i| f16::from_f32(q[h * 2 * HD + i]).to_f32() as f64)
                .collect();
            let scores: Vec<f64> = (0..4)
                .map(|pos| {
                    keys(pos)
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
            let gate: Vec<f64> = (0..HD)
                .map(|i| 1.0 / (1.0 + (-(q[h * 2 * HD + HD + i] as f64)).exp()))
                .collect();
            for i in 0..HD {
                let mut expected = 0.0;
                for (pos, &weight) in weights.iter().enumerate() {
                    let v = f16::from_f32(keys(pos + 100)[i]).to_f32() as f64;
                    expected += weight / total * v;
                }
                expected *= gate[i];
                let delta = (expected - got[h * HD + i] as f64).abs();
                assert!(delta < 1e-5, "head {h}, value {i}: {delta}");
            }
        }
    }

    #[test]
    fn packed_queries_with_shared_prefix_and_distinct_tails_match_separate_calls() {
        let mut k = slab(4);
        let mut v = slab(4);
        store(&mut k, &mut v, 6);
        let tail = [2, 3, 0];
        store_at(&layout(), &mut k, &mut v, &tail, 2, &keys(40), &keys(80));
        let cache = KvView {
            k: &k,
            v: &v,
            layout: layout(),
        };
        let mut queries = query(4);
        queries.extend(query(5));
        queries.extend(query(2));
        let mut separate = attend(&queries[..2 * HEADS * 2 * HD], &k, &v, 6);
        let mut last = vec![0.0; HEADS * HD];
        attention(&mut last, &query(2), &cache, HEADS, &[0, 1], &[3], &tail);
        separate.extend(last);
        let mut tables = table();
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
                        HEADS,
                        &[0, 2, 3],
                        &[6, 3],
                        &tables,
                    );
                });
            assert_eq!(packed, separate);
        }
    }
}
