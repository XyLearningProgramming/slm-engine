//! The AVX2 variant of the 16-bit key/value cache operations. The scalar module's `CacheValues`
//! implementation chooses these when `isa()` reports avx2, fma and f16c. Every value the scalar
//! variant rounds is rounded the same way here, and the arithmetic runs in the same order; the
//! one difference is the score dot product's `f64` partial sums, which are accumulated eight
//! lanes at a time and folded once in a fixed order.

use super::scalar::value;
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

/// The score dot product of one cached position: `f32` products of the 16-bit key and the
/// rounded query, widened to `f64` and accumulated in eight lanes — four from each half of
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
        dot += f64::from(value(keys, i + j) * r);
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
        *acc += value(values, i + j) * weight;
    }
}

/// Attention of one query token and head over the 16-bit cache: the scalar variant's arithmetic
/// in the scalar variant's order, except the score dot product's `f64` partial sums.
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

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::super::scalar;
    use super::super::scenarios;
    use super::*;
    use crate::kernels::CacheFormat;
    use crate::kernels::Isa;
    use crate::kernels::KvLayout;
    use crate::kernels::isa;

    /// Which variant a comparison runs.
    enum Variant {
        Scalar,
        Avx2,
    }

    /// A deterministic pseudo-random stream, so a scenario repeats exactly.
    struct Random(u32);

    impl Random {
        fn new(seed: u32) -> Self {
            Self(seed | 1)
        }

        /// The next value in `[-1, 1)`.
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) as f32 / 8_388_608.0 - 1.0
        }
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
        layout: &KvLayout,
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
        let cache = KvView {
            k,
            v,
            layout: *layout,
        };
        let mut out = vec![0.0f32; rows * heads * hd];
        let mut work = vec![0.0f32; 2 * hd];
        for r in 0..rows {
            for h in 0..heads {
                let end = seq_len - (rows - r);
                let row = (r * heads + h) * hd;
                let output = &mut out[row..][..hd];
                let query = &q[row * 2..][..2 * hd];
                match variant {
                    Variant::Scalar => scalar::attend_f16(
                        output,
                        query,
                        &cache,
                        h / group,
                        table,
                        end,
                        scale,
                        &mut work,
                    ),
                    // SAFETY: the tests run only after `avx2_here()` reported the features.
                    Variant::Avx2 => unsafe {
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
                }
            }
        }
        out
    }

    fn attend_scenario(
        variant: Variant,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        seq_len: usize,
    ) -> Vec<f32> {
        attend_as(
            variant,
            &scenarios::layout(),
            scenarios::HEADS,
            q,
            k,
            v,
            &scenarios::table(),
            seq_len,
        )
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

    #[test]
    fn packs_rows_as_f16() {
        if !avx2_here() {
            skipped();
            return;
        }
        let fixed = vec![0.5, -0.25, 2.0, 1.0];
        let mut random = Random::new(1);
        let odd: Vec<f32> = (0..13).map(|_| random.next_f32()).collect();
        let wide: Vec<f32> = (0..512).map(|_| random.next_f32()).collect();
        for row in [fixed, odd, wide] {
            let mut scalar_bytes = vec![0u8; 2 * row.len()];
            let mut avx2_bytes = vec![0u8; 2 * row.len()];
            scalar::pack_f16(&mut scalar_bytes, &row);
            // SAFETY: this test runs only after `avx2_here()` reported the features.
            unsafe { pack_f16(&mut avx2_bytes, &row) };
            assert_eq!(scalar_bytes, avx2_bytes, "row of {} values", row.len());
        }
    }

    #[test]
    fn a_chunk_equals_the_same_tokens_one_at_a_time() {
        if !avx2_here() {
            skipped();
            return;
        }
        let mut k = scenarios::slab(3);
        let mut v = scenarios::slab(3);
        scenarios::store(&mut k, &mut v, 6);
        let mut chunk = scenarios::query(4);
        chunk.extend(scenarios::query(5));
        let together = attend_scenario(Variant::Avx2, &chunk, &k, &v, 6);
        let expected = attend_scenario(Variant::Scalar, &chunk, &k, &v, 6);
        assert_same_bits(&together, &expected);
        let mut apart = attend_scenario(Variant::Avx2, &scenarios::query(4), &k, &v, 5);
        apart.extend(attend_scenario(
            Variant::Avx2,
            &scenarios::query(5),
            &k,
            &v,
            6,
        ));
        assert_same_bits(&together, &apart);
    }

    #[test]
    fn a_chunk_reads_no_position_after_its_own() {
        if !avx2_here() {
            skipped();
            return;
        }
        let mut k = scenarios::slab(3);
        let mut v = scenarios::slab(3);
        scenarios::store(&mut k, &mut v, 6);
        let mut chunk = scenarios::query(2);
        chunk.extend(scenarios::query(3));
        let before = attend_scenario(Variant::Avx2, &chunk, &k, &v, 4);
        let expected = attend_scenario(Variant::Scalar, &chunk, &k, &v, 4);
        assert_same_bits(&before, &expected);
        let mut k_rows = Vec::new();
        let mut v_rows = Vec::new();
        for pos in 4..6 {
            k_rows.extend(scenarios::keys(pos + 7));
            v_rows.extend(scenarios::keys(pos + 70));
        }
        scenarios::store_at(
            &scenarios::layout(),
            &mut k,
            &mut v,
            &scenarios::table(),
            4,
            &k_rows,
            &v_rows,
        );
        assert_same_bits(&attend_scenario(Variant::Avx2, &chunk, &k, &v, 4), &before);
    }

    #[test]
    fn softmax_matches_the_scalar_variant() {
        if !avx2_here() {
            skipped();
            return;
        }
        let mut k = scenarios::slab(3);
        let mut v = scenarios::slab(3);
        scenarios::store(&mut k, &mut v, 4);
        let q = scenarios::query(3);
        let got = attend_scenario(Variant::Avx2, &q, &k, &v, 4);
        let expected = attend_scenario(Variant::Scalar, &q, &k, &v, 4);
        assert_same_bits(&got, &expected);
    }

    #[test]
    fn packed_queries_with_shared_prefix_and_distinct_tails_match_scalar() {
        if !avx2_here() {
            skipped();
            return;
        }
        let mut k = scenarios::slab(4);
        let mut v = scenarios::slab(4);
        scenarios::store(&mut k, &mut v, 6);
        let tail = [2, 3, 0];
        scenarios::store_at(
            &scenarios::layout(),
            &mut k,
            &mut v,
            &tail,
            2,
            &scenarios::keys(40),
            &scenarios::keys(80),
        );
        let table = scenarios::table();
        let mut queries = scenarios::query(4);
        queries.extend(scenarios::query(5));
        queries.extend(scenarios::query(2));
        let first = 2 * scenarios::HEADS * 2 * scenarios::HD;
        for (q, its_table, seq_len) in [
            (&queries[..first], table.as_slice(), 6usize),
            (&queries[first..], tail.as_slice(), 3usize),
        ] {
            let got = attend_as(
                Variant::Avx2,
                &scenarios::layout(),
                scenarios::HEADS,
                q,
                &k,
                &v,
                its_table,
                seq_len,
            );
            let expected = attend_as(
                Variant::Scalar,
                &scenarios::layout(),
                scenarios::HEADS,
                q,
                &k,
                &v,
                its_table,
                seq_len,
            );
            assert_same_bits(&got, &expected);
        }
    }

    #[test]
    fn matches_the_scalar_variant_on_a_model_shaped_scenario() {
        if !avx2_here() {
            skipped();
            return;
        }
        let layout = KvLayout {
            n_kv_heads: 4,
            head_dim: 128,
            block_tokens: 16,
            pages_per_block: 1,
            format: CacheFormat::F16,
        };
        let table = [7, 2, 11, 0, 5, 9, 1, 6];
        let mut k = vec![0u8; 12 * layout.block_bytes()];
        let mut v = vec![0u8; 12 * layout.block_bytes()];
        let mut random = Random::new(0x5eed);
        let tokens = 100;
        let row = layout.n_kv_heads * layout.head_dim;
        let mut k_rows = Vec::with_capacity(tokens * row);
        let mut v_rows = Vec::with_capacity(tokens * row);
        for _ in 0..tokens {
            k_rows.extend((0..row).map(|_| random.next_f32()));
            v_rows.extend((0..row).map(|_| random.next_f32()));
        }
        scenarios::store_at(&layout, &mut k, &mut v, &table, 0, &k_rows, &v_rows);
        for (t, chunk) in k_rows.chunks(row).enumerate() {
            let mut scalar_bytes = vec![0u8; 2 * row];
            let mut avx2_bytes = vec![0u8; 2 * row];
            scalar::pack_f16(&mut scalar_bytes, chunk);
            // SAFETY: this test runs only after `avx2_here()` reported the features.
            unsafe { pack_f16(&mut avx2_bytes, chunk) };
            assert_eq!(scalar_bytes, avx2_bytes, "token {t}");
        }
        let heads = 16;
        for rows in [1, 40] {
            let q: Vec<f32> = (0..rows * heads * 2 * layout.head_dim)
                .map(|_| random.next_f32())
                .collect();
            let got = attend_as(Variant::Avx2, &layout, heads, &q, &k, &v, &table, tokens);
            let expected = attend_as(Variant::Scalar, &layout, heads, &q, &k, &v, &table, tokens);
            assert_same_bits(&got, &expected);
        }
    }
}
