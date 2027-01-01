//! The AVX2 variant of the key/value cache operations. The scalar module's `CacheValues`
//! implementations choose these when `isa()` reports avx2, fma and f16c. Every value the
//! scalar variant rounds is rounded the same way here, and the arithmetic runs in the same
//! order; the one difference is the score dot product's `f64` partial sums, which are
//! accumulated eight lanes at a time and folded once in a fixed order.

use super::scalar;
use crate::kernels::KvView;
use crate::kernels::sigmoid;
use half::f16;
use std::arch::x86_64::*;

/// Packs `src` as 16-bit values, each rounded to nearest even exactly as `half::from_f32` does.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn pack_f16(dst: &mut [u8], src: &[f32]) {
    let values = src.len().min(dst.len() / 2);
    let mut i = 0;
    while i + 8 <= values {
        let packed = unsafe {
            _mm256_cvtps_ph(
                _mm256_loadu_ps(src[i..].as_ptr()),
                _MM_FROUND_TO_NEAREST_INT,
            )
        };
        unsafe { _mm_storeu_si128(dst[2 * i..].as_mut_ptr().cast(), packed) };
        i += 8;
    }
    for (bytes, &value) in dst[2 * i..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(&src[i..values])
    {
        bytes.copy_from_slice(&f16::from_f32(value).to_le_bytes());
    }
}

/// Packs `src` in groups of 16, byte-identical to the scalar packing with the same
/// scale, the same truncation toward zero of `x * id + 8.5`, and the same clamp at 15. The
/// maximum keeps the earliest of equal values, as the reference's strict comparison does.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn pack_q4(dst: &mut [u8], src: &[f32]) {
    let blocks = src.len() / 16;
    assert!(
        dst.len() >= blocks * 10,
        "the destination holds the packed blocks"
    );
    let magnitude = _mm256_set1_epi32(0x7FFF_FFFF);
    let eight = _mm256_set1_ps(8.5);
    let limit = _mm256_set1_ps(15.0);
    for b in 0..blocks {
        let values = &src[b * 16..][..16];
        let first = unsafe { _mm256_loadu_ps(values.as_ptr()) };
        let second = unsafe { _mm256_loadu_ps(values[8..].as_ptr()) };
        let abs = |packed: __m256| _mm256_and_ps(packed, _mm256_castsi256_ps(magnitude));
        let abs_first = abs(first);
        let abs_second = abs(second);
        let both = _mm256_max_ps(abs_first, abs_second);
        let halved = _mm256_max_ps(both, _mm256_permute2f128_ps(both, both, 1));
        let quarter = _mm256_max_ps(halved, _mm256_permute_ps(halved, 0b01_00_11_10));
        let amax = _mm256_max_ps(quarter, _mm256_permute_ps(quarter, 0b10_01_00_11));
        let mut lanes = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), amax) };
        let max = if lanes[0] == 0.0 {
            0.0
        } else {
            let find = |half: __m256, values: &[f32]| {
                let bits =
                    _mm256_movemask_ps(_mm256_cmp_ps(half, _mm256_set1_ps(lanes[0]), _CMP_EQ_OQ));
                (bits != 0).then(|| values[bits.trailing_zeros() as usize])
            };
            find(abs_first, &values[..8])
                .or_else(|| find(abs_second, &values[8..]))
                .expect("the maximum's magnitude is in the block")
        };
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let by_id = _mm256_set1_ps(id);

        // The nibbles: `x * id + 8.5` truncated toward zero and clamped at 15.
        let nibbles = |packed: __m256| -> [u8; 8] {
            let shifted = _mm256_add_ps(_mm256_mul_ps(packed, by_id), eight);
            let rounded = _mm256_min_ps(_mm256_round_ps(shifted, _MM_FROUND_TO_ZERO), limit);
            let mut lanes = [0i32; 8];
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), _mm256_cvtps_epi32(rounded)) };
            let mut bytes = [0u8; 8];
            for (byte, lane) in bytes.iter_mut().zip(lanes) {
                *byte = lane as u8;
            }
            bytes
        };
        let low = nibbles(first);
        let high = nibbles(second);
        let block = &mut dst[b * 10..][..10];
        block[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..8 {
            block[2 + j] = low[j] | (high[j] << 4);
        }
    }
}

/// `rounded` receives the query rounded to 16-bit and back, as the scalar variant does.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn round_query(rounded: &mut [f32], query: &[f32]) {
    let mut i = 0;
    while i + 8 <= rounded.len() {
        let round_tripped = unsafe {
            _mm256_cvtph_ps(_mm256_cvtps_ph(
                _mm256_loadu_ps(query[i..].as_ptr()),
                _MM_FROUND_TO_NEAREST_INT,
            ))
        };
        unsafe { _mm256_storeu_ps(rounded[i..].as_mut_ptr(), round_tripped) };
        i += 8;
    }
    for (r, &value) in rounded[i..].iter_mut().zip(&query[i..]) {
        *r = f16::from_f32(value).to_f32();
    }
}

/// The score dot product of one cached 16-bit position: `f32` products of the stored value and
/// the rounded query, widened to `f64` and accumulated in eight lanes — four from each half of
/// every eight-value chunk — folded once in a fixed order, with the tail in sequence after them.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot(keys: &[u8], rounded: &[f32]) -> f64 {
    let hd = rounded.len();
    let mut low = _mm256_setzero_pd();
    let mut high = _mm256_setzero_pd();
    let mut i = 0;
    while i + 8 <= hd {
        let key = unsafe { _mm256_cvtph_ps(_mm_loadu_si128(keys[2 * i..].as_ptr().cast())) };
        let products = unsafe { _mm256_mul_ps(key, _mm256_loadu_ps(rounded[i..].as_ptr())) };
        low = _mm256_add_pd(low, _mm256_cvtps_pd(_mm256_castps256_ps128(products)));
        high = _mm256_add_pd(high, _mm256_cvtps_pd(_mm256_extractf128_ps(products, 1)));
        i += 8;
    }
    let mut lanes = [0.0f64; 8];
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), low) };
    unsafe { _mm256_storeu_pd(lanes[4..].as_mut_ptr(), high) };
    let mut dot = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (j, &r) in rounded[i..].iter().enumerate() {
        dot += f64::from(scalar::value(keys, i + j) * r);
    }
    dot
}

/// Scales every accumulator by `factor`, the online softmax's rescale of the values kept so far.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rescale(acc: &mut [f32], factor: f32) {
    let by = _mm256_set1_ps(factor);
    let mut i = 0;
    while i + 8 <= acc.len() {
        let at = acc[i..].as_mut_ptr();
        unsafe { _mm256_storeu_ps(at, _mm256_mul_ps(_mm256_loadu_ps(at), by)) };
        i += 8;
    }
    for acc in &mut acc[i..] {
        *acc *= factor;
    }
}

/// Adds `weight` times the position's 16-bit values to the accumulator: a multiplication and
/// then an addition per value, never a fused multiply-add.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn accumulate(acc: &mut [f32], values: &[u8], weight: f32) {
    let by = _mm256_set1_ps(weight);
    let mut i = 0;
    while i + 8 <= acc.len() {
        let row = unsafe { _mm256_cvtph_ps(_mm_loadu_si128(values[2 * i..].as_ptr().cast())) };
        let at = acc[i..].as_mut_ptr();
        unsafe {
            _mm256_storeu_ps(
                at,
                _mm256_add_ps(_mm256_loadu_ps(at), _mm256_mul_ps(row, by)),
            )
        };
        i += 8;
    }
    for (j, acc) in acc[i..].iter_mut().enumerate() {
        *acc += scalar::value(values, i + j) * weight;
    }
}

/// A group of four heads shares whole blocks. The single-head path also handles a partial block.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn attend_f16(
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
    if out.len() == 4 * hd {
        return unsafe {
            attend_blocks::<4, F16_BYTES>(out, q, cache, kv, block_table, end, scale, work)
        };
    }
    let (query, gate) = q.split_at(hd);
    let (vkq, rounded) = work.split_at_mut(hd);
    unsafe { round_query(rounded, query) };
    vkq.fill(0.0);
    let head_bytes = cache.layout.format.head_bytes(hd);
    let mut m = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    for t in 0..=end {
        let offset = cache.layout.row_offset(block_table, t) + kv * head_bytes;
        let keys = &cache.k[offset..][..head_bytes];
        let score = unsafe { dot(keys, rounded) } as f32 * scale;
        let (ms, vs);
        if score > m {
            let old = m;
            m = score;
            ms = (old - m).exp();
            vs = 1.0;
            unsafe { rescale(vkq, ms) };
        } else {
            ms = 1.0;
            vs = (score - m).exp();
        }
        let values = &cache.v[offset..][..head_bytes];
        unsafe { accumulate(vkq, values, vs) };
        sum = sum * ms + vs;
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for i in 0..hd {
        out[i] = vkq[i] * inv * sigmoid(gate[i]);
    }
}

/// One 16-value block of the 4-bit cache, dequantized as two eight-value chunks in block order:
/// the low nibbles then the high nibbles, each `(nibble - 8) * d` — the subtraction exact, the
/// multiplication rounded once, exactly as the scalar dequantization does.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dequant_block(bytes: &[u8]) -> (__m256, __m256) {
    unsafe {
        let d = _mm256_cvtph_ps(_mm_set1_epi16(i16::from_le_bytes([bytes[0], bytes[1]])));
        let nibbles = _mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes[2..].as_ptr().cast()));
        let low = _mm256_cvtepi32_ps(_mm256_and_si256(nibbles, _mm256_set1_epi32(0x0F)));
        let high = _mm256_cvtepi32_ps(_mm256_srli_epi32(nibbles, 4));
        let eight = _mm256_set1_ps(8.0);
        (
            _mm256_mul_ps(_mm256_sub_ps(low, eight), d),
            _mm256_mul_ps(_mm256_sub_ps(high, eight), d),
        )
    }
}

// Bytes per group of 16 consecutive values in the cache.
const Q4_BYTES: usize = 10;
const F16_BYTES: usize = 32;

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn unpack<const BYTES: usize>(bytes: &[u8; BYTES]) -> (__m256, __m256) {
    match BYTES {
        Q4_BYTES => unsafe { dequant_block(bytes) },
        // SAFETY: the two unaligned loads each cover half of the 32-byte block.
        F16_BYTES => unsafe {
            (
                _mm256_cvtph_ps(_mm_loadu_si128(bytes.as_ptr().cast())),
                _mm256_cvtph_ps(_mm_loadu_si128(bytes[16..].as_ptr().cast())),
            )
        },
        _ => unreachable!(),
    }
}

/// Each KV block serves all N queries before advancing. The reduction within a head
/// stays in the same lane and token order as the single-head kernel.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_blocks<const N: usize, const BYTES: usize>(
    keys: &[u8],
    rounded: &[f32],
    hd: usize,
) -> [f32; N] {
    let mut low = [_mm256_setzero_pd(); N];
    let mut high = [_mm256_setzero_pd(); N];
    for (b, bytes) in keys.as_chunks::<BYTES>().0.iter().enumerate() {
        let (first, second) = unsafe { unpack(bytes) };
        for h in 0..N {
            let q = &rounded[h * hd + b * 16..][..16];
            let products = unsafe {
                [
                    _mm256_mul_ps(first, _mm256_loadu_ps(q.as_ptr())),
                    _mm256_mul_ps(second, _mm256_loadu_ps(q[8..].as_ptr())),
                ]
            };
            for v in products {
                low[h] = _mm256_add_pd(low[h], _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
                high[h] = _mm256_add_pd(high[h], _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
            }
        }
    }
    let mut scores = [0.0; N];
    for h in 0..N {
        let mut lanes = [0.0f64; 8];
        unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), low[h]) };
        unsafe { _mm256_storeu_pd(lanes[4..].as_mut_ptr(), high[h]) };
        scores[h] = (((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))) as f32;
    }
    scores
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn accumulate_blocks<const N: usize, const BYTES: usize>(
    acc: &mut [f32],
    values: &[u8],
    weights: [f32; N],
    hd: usize,
) {
    for (b, bytes) in values.as_chunks::<BYTES>().0.iter().enumerate() {
        let (first, second) = unsafe { unpack(bytes) };
        for (h, &weight) in weights.iter().enumerate() {
            let by = _mm256_set1_ps(weight);
            let dst = &mut acc[h * hd + b * 16..][..16];
            for (packed, at) in [(first, dst.as_mut_ptr()), (second, dst[8..].as_mut_ptr())] {
                unsafe {
                    _mm256_storeu_ps(
                        at,
                        _mm256_add_ps(_mm256_loadu_ps(at), _mm256_mul_ps(packed, by)),
                    )
                };
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn attend_q4(
    out: &mut [f32],
    q: &[f32],
    cache: &KvView,
    kv: usize,
    block_table: &[u32],
    end: usize,
    scale: f32,
    work: &mut [f32],
) {
    unsafe {
        if out.len() == 4 * cache.layout.head_dim {
            attend_blocks::<4, Q4_BYTES>(out, q, cache, kv, block_table, end, scale, work)
        } else {
            attend_blocks::<1, Q4_BYTES>(out, q, cache, kv, block_table, end, scale, work)
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attend_blocks<const N: usize, const BYTES: usize>(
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
    debug_assert!(hd.is_multiple_of(16));
    debug_assert_eq!(cache.layout.format.head_bytes(16), BYTES);
    let (vkq, rounded) = work.split_at_mut(N * hd);
    for h in 0..N {
        unsafe { round_query(&mut rounded[h * hd..][..hd], &q[h * 2 * hd..][..hd]) };
    }
    vkq.fill(0.0);
    let head_bytes = cache.layout.format.head_bytes(hd);
    let mut maxima = [f32::NEG_INFINITY; N];
    let mut sums = [0.0f32; N];
    for t in 0..=end {
        let offset = cache.layout.row_offset(block_table, t) + kv * head_bytes;
        let keys = &cache.k[offset..][..head_bytes];
        let scores = unsafe { dot_blocks::<N, BYTES>(keys, rounded, hd) };
        let mut weights = [0.0; N];
        for h in 0..N {
            let score = scores[h] * scale;
            if score > maxima[h] {
                let factor = (maxima[h] - score).exp();
                maxima[h] = score;
                unsafe { rescale(&mut vkq[h * hd..][..hd], factor) };
                sums[h] *= factor;
                weights[h] = 1.0;
            } else {
                weights[h] = (score - maxima[h]).exp();
            }
            sums[h] += weights[h];
        }
        let values = &cache.v[offset..][..head_bytes];
        unsafe { accumulate_blocks::<N, BYTES>(vkq, values, weights, hd) };
    }
    for (h, sum) in sums.into_iter().enumerate() {
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        let gate = &q[(2 * h + 1) * hd..][..hd];
        for i in 0..hd {
            out[h * hd + i] = vkq[h * hd + i] * inv * sigmoid(gate[i]);
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::super::scenarios;
    use super::*;
    use crate::kernels::CacheFormat;
    use crate::kernels::Isa;
    use crate::kernels::KvLayout;
    use crate::kernels::ThreadPool;
    use crate::kernels::isa;

    /// Which variant a comparison runs.
    #[derive(Clone, Copy)]
    enum Variant {
        Scalar,
        Avx2,
    }

    fn avx2_here() -> bool {
        isa() == Isa::Avx2
    }

    fn skipped() {
        println!("skipped: this CPU lacks avx2, fma or f16c");
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_as(
        variant: Variant,
        layout: KvLayout,
        heads: usize,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        table: &[u32],
        seq_len: usize,
    ) -> Vec<f32> {
        let hd = layout.head_dim;
        let rows = q.len() / (heads * 2 * hd);
        let group = heads / layout.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let cache = KvView { k, v, layout };
        let mut out = vec![0.0f32; rows * heads * hd];
        let mut work = vec![0.0f32; 2 * hd];
        for r in 0..rows {
            for h in 0..heads {
                let end = seq_len - (rows - r);
                let row = (r * heads + h) * hd;
                let output = &mut out[row..][..hd];
                let query = &q[row * 2..][..2 * hd];
                match (variant, layout.format) {
                    (Variant::Scalar, CacheFormat::F16) => scalar::attend_f16(
                        output,
                        query,
                        &cache,
                        h / group,
                        table,
                        end,
                        scale,
                        &mut work,
                    ),
                    (Variant::Avx2, CacheFormat::F16) => unsafe {
                        attend_f16(
                            output,
                            query,
                            &cache,
                            h / group,
                            table,
                            end,
                            scale,
                            &mut work,
                        )
                    },
                    (Variant::Scalar, CacheFormat::Q4) => scalar::attend_q4(
                        output,
                        query,
                        &cache,
                        h / group,
                        table,
                        end,
                        scale,
                        &mut work,
                    ),
                    (Variant::Avx2, CacheFormat::Q4) => unsafe {
                        attend_q4(
                            output,
                            query,
                            &cache,
                            h / group,
                            table,
                            end,
                            scale,
                            &mut work,
                        )
                    },
                }
            }
        }
        out
    }

    fn attend_scenario(
        variant: Variant,
        s: &scenarios::Scenario,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        seq_len: usize,
    ) -> Vec<f32> {
        attend_as(variant, s.layout(), s.heads(), q, k, v, &s.table(), seq_len)
    }

    fn assert_same_bits(got: &[f32], expected: &[f32]) {
        for (i, (got, expected)) in got.iter().zip(expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "value {i}: {got} vs {expected}"
            );
        }
    }

    /// One scenario: the AVX2 attention against the scalar one, the AVX2 chunk forms against
    /// the one-token-at-a-time form, and a chunk's blindness to positions after its own.
    fn scenario_matches_scalar(
        s: &scenarios::Scenario,
        store_tokens: usize,
        attend_seq_len: usize,
    ) {
        if !avx2_here() {
            skipped();
            return;
        }
        let mut k = s.slab(4);
        let mut v = s.slab(4);
        s.store(&mut k, &mut v, store_tokens);
        let mut chunk = s.query(store_tokens - 2);
        chunk.extend(s.query(store_tokens - 1));
        let together = attend_scenario(Variant::Avx2, s, &chunk, &k, &v, attend_seq_len);
        let expected = attend_scenario(Variant::Scalar, s, &chunk, &k, &v, attend_seq_len);
        assert_same_bits(&together, &expected);
        let mut apart = attend_scenario(
            Variant::Avx2,
            s,
            &s.query(store_tokens - 2),
            &k,
            &v,
            attend_seq_len - 1,
        );
        apart.extend(attend_scenario(
            Variant::Avx2,
            s,
            &s.query(store_tokens - 1),
            &k,
            &v,
            attend_seq_len,
        ));
        assert_same_bits(&together, &apart);

        let mut read_ahead = s.query(attend_seq_len - 2);
        read_ahead.extend(s.query(attend_seq_len - 1));
        let before = attend_scenario(Variant::Avx2, s, &read_ahead, &k, &v, attend_seq_len);
        let expected = attend_scenario(Variant::Scalar, s, &read_ahead, &k, &v, attend_seq_len);
        assert_same_bits(&before, &expected);
        let mut k_rows = Vec::new();
        let mut v_rows = Vec::new();
        for pos in attend_seq_len..store_tokens {
            k_rows.extend(s.keys(pos + 7));
            v_rows.extend(s.keys(pos + 70));
        }
        if !k_rows.is_empty() {
            s.store_at(&mut k, &mut v, &s.table(), attend_seq_len, &k_rows, &v_rows);
        }
        assert_same_bits(
            &attend_scenario(Variant::Avx2, s, &read_ahead, &k, &v, attend_seq_len),
            &before,
        );
    }

    #[test]
    fn the_small_scenarios_match_the_scalar_variant() {
        scenario_matches_scalar(&scenarios::Scenario::f16(), 6, 4);
        scenario_matches_scalar(&scenarios::Scenario::q4(), 6, 4);
    }

    #[test]
    fn softmax_scenarios_match_the_scalar_variant() {
        scenario_matches_scalar(&scenarios::Scenario::f16(), 4, 4);
        scenario_matches_scalar(&scenarios::Scenario::q4(), 4, 4);
    }

    #[test]
    fn shared_prefixes_with_distinct_tails_match_the_scalar_variant() {
        if !avx2_here() {
            skipped();
            return;
        }
        for s in [scenarios::Scenario::f16(), scenarios::Scenario::q4()] {
            let heads = s.heads();
            let hd = s.layout().head_dim;
            let mut k = s.slab(4);
            let mut v = s.slab(4);
            s.store(&mut k, &mut v, 6);
            let tail = [2, 3, 0];
            s.store_at(&mut k, &mut v, &tail, 2, &s.keys(40), &s.keys(80));
            let table = s.table();
            let mut queries = s.query(4);
            queries.extend(s.query(5));
            queries.extend(s.query(2));
            let first = 2 * heads * 2 * hd;
            for (q, its_table, seq_len) in [
                (&queries[..first], table.as_slice(), 6usize),
                (&queries[first..], tail.as_slice(), 3usize),
            ] {
                let got = attend_as(
                    Variant::Avx2,
                    s.layout(),
                    heads,
                    q,
                    &k,
                    &v,
                    its_table,
                    seq_len,
                );
                let expected = attend_as(
                    Variant::Scalar,
                    s.layout(),
                    heads,
                    q,
                    &k,
                    &v,
                    its_table,
                    seq_len,
                );
                assert_same_bits(&got, &expected);
            }
        }
    }

    #[test]
    fn f16_packs_rows_as_the_scalar_variant_does() {
        if !avx2_here() {
            skipped();
            return;
        }
        let mut random = scenarios::Random::new(1);
        for row in [
            vec![0.5, -0.25, 2.0, 1.0],
            (0..13).map(|_| random.next_f32()).collect::<Vec<_>>(),
            (0..512).map(|_| random.next_f32()).collect::<Vec<_>>(),
        ] {
            let mut scalar_bytes = vec![0u8; 2 * row.len()];
            let mut avx2_bytes = vec![0u8; 2 * row.len()];
            scalar::pack_f16(&mut scalar_bytes, &row);
            // SAFETY: this test runs only after `avx2_here()` reported the features.
            unsafe { pack_f16(&mut avx2_bytes, &row) };
            assert_eq!(scalar_bytes, avx2_bytes, "row of {} values", row.len());
        }
    }

    #[test]
    fn q4_packs_rows_as_the_scalar_variant_does() {
        if !avx2_here() {
            skipped();
            return;
        }
        for row in scenarios::q4_pack_rows() {
            let mut scalar_bytes = vec![0u8; row.len() / 16 * 10];
            let mut avx2_bytes = vec![0u8; row.len() / 16 * 10];
            scalar::pack_q4(&mut scalar_bytes, &row);
            // SAFETY: this test runs only after `avx2_here()` reported the features.
            unsafe { pack_q4(&mut avx2_bytes, &row) };
            assert_eq!(scalar_bytes, avx2_bytes, "row of {} values", row.len());
        }
    }

    #[test]
    fn matches_the_scalar_variant_on_a_model_shaped_scenario() {
        if !avx2_here() {
            skipped();
            return;
        }
        let pools = [2, 4].map(|n| ThreadPool::new(n).unwrap());
        for (format, n_kv_heads, head_dim) in [
            (CacheFormat::F16, 4, 128),
            (CacheFormat::Q4, 4, 128),
            (CacheFormat::F16, 2, 256),
            (CacheFormat::Q4, 2, 256),
            (CacheFormat::F16, 2, 19),
        ] {
            let layout = KvLayout {
                n_kv_heads,
                head_dim,
                block_tokens: 16,
                pages_per_block: 1,
                format,
            };
            let table = [7, 2, 11, 0, 5, 9, 1, 6];
            let mut k = vec![0u8; 12 * layout.block_bytes()];
            let mut v = vec![0u8; 12 * layout.block_bytes()];
            let mut random = scenarios::Random::new(0x5eed);
            let tokens = 100;
            let row = layout.n_kv_heads * layout.head_dim;
            let mut k_rows = Vec::with_capacity(tokens * row);
            let mut v_rows = Vec::with_capacity(tokens * row);
            for _ in 0..tokens {
                k_rows.extend((0..row).map(|_| random.next_f32()));
                v_rows.extend((0..row).map(|_| random.next_f32()));
            }
            scenarios::store_with(&layout, &table, &mut k, &mut v, &k_rows, &v_rows);
            if format == CacheFormat::Q4 {
                for (t, chunk) in k_rows.chunks(row).enumerate() {
                    let mut scalar_bytes = vec![0u8; chunk.len() / 16 * 10];
                    let mut avx2_bytes = vec![0u8; chunk.len() / 16 * 10];
                    scalar::pack_q4(&mut scalar_bytes, chunk);
                    // SAFETY: this test runs only after `avx2_here()` reported the features.
                    unsafe { pack_q4(&mut avx2_bytes, chunk) };
                    assert_eq!(scalar_bytes, avx2_bytes, "token {t}");
                }
            }
            let heads = 4 * n_kv_heads;
            for rows in [1, 2, 40] {
                let q: Vec<f32> = (0..rows * heads * 2 * layout.head_dim)
                    .map(|_| random.next_f32())
                    .collect();
                let got = attend_as(Variant::Avx2, layout, heads, &q, &k, &v, &table, tokens);
                let expected =
                    attend_as(Variant::Scalar, layout, heads, &q, &k, &v, &table, tokens);
                assert_same_bits(&got, &expected);
                let mut dispatched = vec![0.0; got.len()];
                let cache = KvView {
                    layout,
                    k: &k,
                    v: &v,
                };
                // With two KV heads and a single token only the smaller pool can group.
                for pool in &pools {
                    dispatched.fill(f32::NAN);
                    pool.install(|| {
                        scalar::attention(
                            &mut dispatched,
                            &q,
                            &cache,
                            heads,
                            &[0, rows as u32],
                            &[tokens as u32],
                            &table,
                        );
                    });
                    assert_same_bits(&dispatched, &expected);
                }
            }
        }
    }
}
