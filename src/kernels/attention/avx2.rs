//! The AVX2 variant of the key/value cache operations. The scalar module's `CacheValues`
//! implementations choose these when `isa()` reports avx2, fma and f16c. The packing is
//! byte-identical to the scalar packing; the attention reads in llama.cpp's flash-attention
//! numerics (`ggml_compute_forward_flash_attn_ext` and `ggml_v_expf`): 32-bit score sums,
//! eight scores exponentiated at once, and fused multiply-adds in the value accumulation.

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

/// Packs `src` in llama.cpp's `q4_0` layout, byte-identical to the scalar packing: the same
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

/// The vector exponential, a port of llama.cpp's `ggml_v_expf` (`vec.h`): the same range
/// reduction over `log2(e)` and a two-term `ln 2`, the same degree-seven polynomial in the
/// reduced argument, and the same correction branches for large `|n|`, so the result is
/// llama.cpp's.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn v_expf(x: __m256) -> __m256 {
    // The constants are the hex float literals of `ggml_v_expf`, spelt as their bits.
    let r = _mm256_set1_ps(f32::from_bits(0x4B40_0000));
    let log2_e = _mm256_set1_ps(f32::from_bits(0x3FB8_AA3B));
    let ln2_hi = _mm256_set1_ps(f32::from_bits(0x3F31_7200));
    let ln2_lo = _mm256_set1_ps(f32::from_bits(0x35BF_BE8E));
    let z = _mm256_fmadd_ps(x, log2_e, r);
    let n = _mm256_sub_ps(z, r);
    let b = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, x));
    let e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    let k = _mm256_castsi256_ps(_mm256_add_epi32(
        e,
        _mm256_castps_si256(_mm256_set1_ps(1.0)),
    ));
    let c = _mm256_castps_si256(_mm256_cmp_ps(
        _mm256_andnot_ps(_mm256_set1_ps(-0.0), n),
        _mm256_set1_ps(126.0),
        _CMP_GT_OQ,
    ));
    let u = _mm256_mul_ps(b, b);
    let c3 = _mm256_set1_ps(f32::from_bits(0x3C07_2010));
    let c2 = _mm256_set1_ps(f32::from_bits(0x3D2B_9F17));
    let c1 = _mm256_set1_ps(f32::from_bits(0x3E2A_AF33));
    let c0 = _mm256_set1_ps(f32::from_bits(0x3EFF_FEDB));
    let cl = _mm256_set1_ps(f32::from_bits(0x3F7F_FFF6));
    let j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(c3, b, c2), u, _mm256_fmadd_ps(c1, b, c0)),
        u,
        _mm256_mul_ps(cl, b),
    );
    if _mm256_movemask_ps(_mm256_castsi256_ps(c)) == 0 {
        return _mm256_fmadd_ps(j, k, k);
    }
    let g = _mm256_and_si256(
        _mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
        _mm256_set1_epi32(0x8200_0000u32 as i32),
    );
    let s1 = _mm256_castsi256_ps(_mm256_add_epi32(
        g,
        _mm256_set1_epi32(0x7F00_0000u32 as i32),
    ));
    let s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    let d = _mm256_castps_si256(_mm256_cmp_ps(
        _mm256_andnot_ps(_mm256_set1_ps(-0.0), n),
        _mm256_set1_ps(192.0),
        _CMP_GT_OQ,
    ));
    _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(
            _mm256_castsi256_ps(d),
            _mm256_or_ps(
                _mm256_and_ps(
                    _mm256_castsi256_ps(c),
                    _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1),
                ),
                _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)),
            ),
        ),
    )
}

/// One 16-value block of the 4-bit cache, dequantized as two eight-value chunks in block order:
/// the low nibbles then the high nibbles, each `(nibble - 8) * d`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dequant_block(bytes: &[u8]) -> (__m256, __m256) {
    unsafe {
        let d = _mm256_set1_ps(f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32());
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

/// Attention of one query token and head over the cache in llama.cpp's flash-attention
/// numerics, shared by both formats once a position's key and value values reach `f32`
/// vectors: `key_chunk` and `value_chunk` hand eight values of a position's row (the byte
/// offset of the row and the chunk's index), and `value_at` reads single values for the
/// head-dimension tail. The score is the 32-bit dot of `ggml_vec_dot_f32` (four fused
/// multiply-add accumulators folded pairwise, a scalar tail); the online softmax takes the
/// maximum over a tile of eight positions, rescales by the scalar exponential of the old
/// maximum minus the new (as the tiled kernel's `expf`), takes the eight weights at once with
/// `v_expf` and accumulates the values with `_mm256_fmadd_ps`, as `ggml_vec_soft_max_f32` and
/// the tiled kernel's value accumulation do.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attend_flash(
    out: &mut [f32],
    q: &[f32],
    cache: &KvView,
    kv: usize,
    block_table: &[u32],
    end: usize,
    scale: f32,
    work: &mut [f32],
    key_chunk: impl Fn(usize, usize) -> __m256,
    value_chunk: impl Fn(usize, usize) -> __m256,
    value_at: impl Fn(usize, usize) -> f32,
    key_at: impl Fn(usize, usize) -> f32,
) {
    let hd = cache.layout.head_dim;
    let (query, gate) = q.split_at(hd);
    let (vkq, rounded) = work.split_at_mut(hd);
    unsafe { round_query(rounded, query) };
    vkq.fill(0.0);
    let head_bytes = cache.layout.format.head_bytes(hd);
    let mut m = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    let mut scores = [0.0f32; 8];
    let mut weights = [0.0f32; 8];
    let mut t = 0;
    while t <= end {
        let tile = (end + 1 - t).min(8);
        // The tile's positions, resolved to byte offsets once: the value accumulation reads
        // each position's row chunk by chunk and must not repeat the block-table lookup. Only
        // the tile's own positions are resolved — a row beyond `end` may name no block.
        let mut offsets = [0usize; 8];
        for (j, offset) in offsets.iter_mut().enumerate().take(tile) {
            *offset = cache.layout.row_offset(block_table, t + j) + kv * head_bytes;
        }
        let offset = |j: usize| offsets[j];
        for (j, score) in scores.iter_mut().enumerate() {
            *score = if j < tile {
                (unsafe { dot(offset(j), &key_chunk, &key_at, rounded, hd) }) * scale
            } else {
                f32::NEG_INFINITY
            };
        }
        let tile_max = scores[..tile]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mnew = m.max(tile_max);
        if mnew > m {
            let ms = (m - mnew).exp();
            unsafe { rescale(vkq, ms) };
            sum *= ms;
            m = mnew;
        }
        let weights_vec = unsafe {
            v_expf(_mm256_sub_ps(
                _mm256_loadu_ps(scores.as_ptr()),
                _mm256_set1_ps(m),
            ))
        };
        unsafe { _mm256_storeu_ps(weights.as_mut_ptr(), weights_vec) };
        // The tile's weight sum, reduced as `ggml_vec_soft_max_f32` reduces its eight lanes.
        let halves = _mm_add_ps(
            _mm256_extractf128_ps(weights_vec, 1),
            _mm256_castps256_ps128(weights_vec),
        );
        let folded = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
        let total = _mm_add_ss(folded, _mm_movehdup_ps(folded));
        sum += _mm_cvtss_f32(total);
        // The value accumulation, llama.cpp's `simd_gemm(VKQ32, KQ, V32)`: one weight per
        // position, broadcast once, accumulated over the position's whole row.
        for (j, &scalar_weight) in weights.iter().enumerate().take(tile) {
            let weight = _mm256_set1_ps(scalar_weight);
            let row = offset(j);
            for c in 0..hd / 8 {
                let at = vkq[c * 8..].as_mut_ptr();
                unsafe {
                    _mm256_storeu_ps(
                        at,
                        _mm256_fmadd_ps(value_chunk(row, c), weight, _mm256_loadu_ps(at)),
                    )
                };
            }
            for (i, acc) in vkq.iter_mut().enumerate().skip(hd / 8 * 8) {
                *acc += value_at(row, i) * scalar_weight;
            }
        }
        t += 8;
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    for ((out, acc), gate) in out.iter_mut().zip(vkq.iter()).zip(gate) {
        *out = *acc * inv * sigmoid(*gate);
    }
}

/// The 32-bit dot of one cached position's row at `offset` with the rounded query, llama.cpp's
/// `ggml_vec_dot_f32` in its AVX2 form: four fused multiply-add accumulators over steps of 32
/// values, folded pairwise, with the leftover values in sequence.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot(
    offset: usize,
    key_chunk: &impl Fn(usize, usize) -> __m256,
    key_at: &impl Fn(usize, usize) -> f32,
    rounded: &[f32],
    hd: usize,
) -> f32 {
    let mut sums = [
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    ];
    let chunks = hd / 8;
    let mut c = 0;
    while c + 4 <= chunks {
        for (s, j) in sums.iter_mut().zip(0..4) {
            *s = unsafe {
                _mm256_fmadd_ps(
                    key_chunk(offset, c + j),
                    _mm256_loadu_ps(rounded[(c + j) * 8..].as_ptr()),
                    *s,
                )
            };
        }
        c += 4;
    }
    while c < chunks {
        sums[0] = unsafe {
            _mm256_fmadd_ps(
                key_chunk(offset, c),
                _mm256_loadu_ps(rounded[c * 8..].as_ptr()),
                sums[0],
            )
        };
        c += 1;
    }
    sums[0] = _mm256_add_ps(sums[0], sums[2]);
    sums[1] = _mm256_add_ps(sums[1], sums[3]);
    sums[0] = _mm256_add_ps(sums[0], sums[1]);
    let halves = _mm_add_ps(
        _mm256_castps256_ps128(sums[0]),
        _mm256_extractf128_ps(sums[0], 1),
    );
    let folded = _mm_hadd_ps(halves, halves);
    let mut dot = _mm_cvtss_f32(_mm_hadd_ps(folded, folded));
    for (value, &query) in rounded.iter().enumerate().skip(c * 8) {
        dot += key_at(offset, value) * query;
    }
    dot
}

/// Scales every accumulator by `factor`, the online softmax's rescale of the values kept so
/// far when the maximum moved.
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

/// Attention of one query token and head over the 16-bit cache.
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
    unsafe {
        attend_flash(
            out,
            q,
            cache,
            kv,
            block_table,
            end,
            scale,
            work,
            |offset, chunk| {
                _mm256_cvtph_ps(_mm_loadu_si128(
                    cache.k[offset + chunk * 16..].as_ptr().cast(),
                ))
            },
            |offset, chunk| {
                _mm256_cvtph_ps(_mm_loadu_si128(
                    cache.v[offset + chunk * 16..].as_ptr().cast(),
                ))
            },
            |offset, i| scalar::value(&cache.v[offset..], i),
            |offset, i| scalar::value(&cache.k[offset..], i),
        )
    }
}

/// Attention of one query token and head over the 4-bit cache.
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
    let chunks = |bytes: &[u8], offset: usize, chunk: usize| unsafe {
        let (first, second) = dequant_block(&bytes[offset + chunk / 2 * 10..][..10]);
        if chunk.is_multiple_of(2) {
            first
        } else {
            second
        }
    };
    let at = |bytes: &[u8], offset: usize, i: usize| {
        let block = &bytes[offset + i / 16 * 10..][..10];
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let byte = block[2 + i % 8];
        let nibble = if i % 16 < 8 { byte & 0x0F } else { byte >> 4 };
        (nibble as f32 - 8.0) * d
    };
    unsafe {
        attend_flash(
            out,
            q,
            cache,
            kv,
            block_table,
            end,
            scale,
            work,
            |offset, chunk| chunks(cache.k, offset, chunk),
            |offset, chunk| chunks(cache.v, offset, chunk),
            |offset, i| at(cache.v, offset, i),
            |offset, i| at(cache.k, offset, i),
        )
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::super::scenarios;
    use super::*;
    use crate::kernels::CacheFormat;
    use crate::kernels::Isa;
    use crate::kernels::KvLayout;
    use crate::kernels::isa;

    /// Which variant a comparison runs.
    #[derive(Clone, Copy)]
    enum Variant {
        Scalar,
        Avx2,
    }

    /// The tolerance the AVX2 attention is held to against the scalar reference: each output
    /// differs by at most `2e-5` measured absolutely, or by at most `2e-5` relative to the
    /// reference value.
    const ABS_TOLERANCE: f64 = 2e-5;
    const REL_TOLERANCE: f64 = 2e-5;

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

    /// Measures the AVX2 attention against the scalar reference and holds it to the tolerance,
    /// printing the largest absolute and relative difference the scenario showed.
    fn assert_close(name: &str, got: &[f32], expected: &[f32]) {
        let (mut largest_abs, mut largest_rel) = (0.0f64, 0.0f64);
        for (i, (got, expected)) in got.iter().zip(expected).enumerate() {
            let delta = f64::from(got - expected).abs();
            largest_abs = largest_abs.max(delta);
            let rel = if *expected == 0.0 {
                0.0
            } else {
                delta / f64::from(expected.abs())
            };
            largest_rel = largest_rel.max(rel);
            assert!(
                delta <= ABS_TOLERANCE || rel <= REL_TOLERANCE,
                "{name}, value {i}: {got} vs {expected} (absolute {delta:.3e}, relative {rel:.3e})"
            );
        }
        println!(
            "{name}: largest absolute difference {largest_abs:.3e}, largest relative difference {largest_rel:.3e}"
        );
    }

    /// One scenario: the AVX2 attention against the scalar one, the AVX2 chunk forms against
    /// the one-token-at-a-time form, and a chunk's blindness to positions after its own.
    fn scenario_matches_scalar(
        name: &str,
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
        assert_close(name, &together, &expected);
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
        assert_close(name, &before, &expected);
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
        scenario_matches_scalar("small f16", &scenarios::Scenario::f16(), 6, 4);
        scenario_matches_scalar("small q4", &scenarios::Scenario::q4(), 6, 4);
    }

    #[test]
    fn softmax_scenarios_match_the_scalar_variant() {
        scenario_matches_scalar("softmax f16", &scenarios::Scenario::f16(), 4, 4);
        scenario_matches_scalar("softmax q4", &scenarios::Scenario::q4(), 4, 4);
    }

    #[test]
    fn shared_prefixes_with_distinct_tails_match_the_scalar_variant() {
        if !avx2_here() {
            skipped();
            return;
        }
        for (name, s) in [
            ("shared prefixes f16", scenarios::Scenario::f16()),
            ("shared prefixes q4", scenarios::Scenario::q4()),
        ] {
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
                assert_close(name, &got, &expected);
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
        for format in [CacheFormat::F16, CacheFormat::Q4] {
            let layout = KvLayout {
                n_kv_heads: 4,
                head_dim: 128,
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
            let heads = 16;
            for rows in [1, 40] {
                let q: Vec<f32> = (0..rows * heads * 2 * layout.head_dim)
                    .map(|_| random.next_f32())
                    .collect();
                let got = attend_as(Variant::Avx2, layout, heads, &q, &k, &v, &table, tokens);
                let expected =
                    attend_as(Variant::Scalar, layout, heads, &q, &k, &v, &table, tokens);
                assert_close(
                    &format!("model shaped {format:?}, {rows} rows"),
                    &got,
                    &expected,
                );
            }
        }
    }

    #[test]
    fn the_exponential_matches_llama_cpp() {
        if !avx2_here() {
            skipped();
            return;
        }
        // `ggml_v_expf` is accurate to about two units in the last place over its working
        // range; outside it, the correction branches take over and the result underflows or
        // overflows exactly as the scalar exponential does.
        let mut x = 0.0f32;
        while x < 88.0 {
            let mut lanes = [x; 8];
            lanes[7] = -x;
            // SAFETY: this test runs only after `avx2_here()` reported the features.
            let got = unsafe { v_expf(_mm256_loadu_ps(lanes.as_ptr())) };
            let mut values = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(values.as_mut_ptr(), got) };
            for (lane, &value) in values.iter().enumerate() {
                let expected = if lane == 7 { (-x).exp() } else { x.exp() };
                let delta = f64::from(value - expected).abs();
                assert!(
                    delta <= 2.0 * f64::from(expected.abs()) * 2.0f64.powi(-23),
                    "exp({x}): {value} vs {expected}"
                );
            }
            x += 0.03125;
        }
        for x in [
            f32::NEG_INFINITY,
            -200.0,
            -88.0,
            0.0,
            88.0,
            100.0,
            f32::INFINITY,
        ] {
            let lanes = [x; 8];
            // SAFETY: this test runs only after `avx2_here()` reported the features.
            let got = unsafe { v_expf(_mm256_loadu_ps(lanes.as_ptr())) };
            let mut values = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(values.as_mut_ptr(), got) };
            let expected = x.exp();
            assert_eq!(values[0].to_bits(), expected.to_bits(), "exp({x})");
        }
    }
}
