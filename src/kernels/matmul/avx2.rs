//! The AVX2 dots behind `kernels::matmul`. Everything here compiles only on x86_64, where the
//! intrinsics exist; the functions run only under `Isa::Avx2` (see `rows.rs`).
//!
//! The scalar dots keep one f32 lane per value position modulo 8, so the integer kernels cannot
//! use llama.cpp's lane structure, which mixes several residues in one 32-bit lane. Instead each
//! 32-value chunk is permuted so `maddubs` pairs value `m` with value `m + 8` (same residue),
//! and `interleave_pairs` folds the two 16-value halves so every 32-bit lane of the final
//! `madd` holds exactly one of the scalar path's lanes. The integer sums are exact, so equality
//! with the scalar result is decided by the float epilogue, which mirrors the scalar path: no
//! fused multiply-add, the minimum term per super-block in scalar code, and the eight lanes
//! folded in lane order at the end.

use core::arch::x86_64::*;

use super::rows::Q8_0Activations;
use super::rows::Q8K;
use super::rows::QK_K;
use super::rows::QK8_0;
use super::scalar::k_scales_and_mins;
use crate::kernels::formats::f16_at;
use crate::kernels::formats::scale_min_k4;
use crate::weights::Quant;

/// Byte `2m` of each 16-value half holds value `m` and byte `2m + 1` holds value `m + 8`, so
/// every `maddubs` lane holds one residue class modulo 8.
const PAIR_MASK: [u8; 32] = [
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, //
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15,
];

/// Lays the two 16-value halves of a chunk's `maddubs` result as alternating 16-bit lanes, so
/// the following `madd` pairs sub-block A's lane `k` with sub-block B's lane `k` in one 32-bit
/// lane: exactly the scalar path's lane `k`.
fn interleave_pairs(p: __m256i) -> __m256i {
    // SAFETY: register permutation, no memory access.
    unsafe {
        let a = _mm256_permute4x64_epi64(p, 0x54);
        let b = _mm256_permute4x64_epi64(p, 0xFE);
        _mm256_unpacklo_epi16(a, b)
    }
}

/// Adds the eight f32 lanes to `sumf` in lane order, as the scalar path folds its lane array.
fn fold_lanes(acc: __m256, mut sumf: f32) -> f32 {
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` is 32 bytes of writable memory for an unaligned store.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    for lane in lanes {
        sumf += lane;
    }
    sumf
}

/// Horizontally adds eight f32 lanes; llama.cpp's `hsum_float_8`. The Q8_0 sums it folds are
/// integers below 2^24, so the additions are exact regardless of order.
fn hsum_float_8(x: __m256) -> f32 {
    // SAFETY: register arithmetic, no memory access.
    unsafe {
        let mut res = _mm256_extractf128_ps(x, 1);
        res = _mm_add_ps(res, _mm256_castps256_ps128(x));
        res = _mm_add_ps(res, _mm_movehl_ps(res, res));
        res = _mm_add_ss(res, _mm_movehdup_ps(res));
        _mm_cvtss_f32(res)
    }
}

/// The Q4_K row dot on AVX2, adapted from llama.cpp's `ggml_vec_dot_q4_K_q8_K`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q4_k(row: &[u8], y: &Q8K) -> f32 {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let bytes = Quant::Q4K.block_bytes();
        let m4 = _mm256_set1_epi8(0xF);
        let pair = _mm256_loadu_si256(PAIR_MASK.as_ptr() as *const __m256i);
        let mut acc = _mm256_setzero_ps();
        let mut sumf = 0.0f32;
        for (ib, b) in row.chunks_exact(bytes).enumerate() {
            let scales: [u8; 12] = b[4..16].try_into().unwrap();
            let d = f16_at(b, 0) * y.d[ib];
            let dmin = f16_at(b, 2) * y.d[ib];
            let mut sumi = _mm256_setzero_si256();
            for g in 0..4 {
                let pbits = _mm256_shuffle_epi8(
                    _mm256_loadu_si256(b[16 + 32 * g..].as_ptr() as *const __m256i),
                    pair,
                );
                for half in 0..2 {
                    let c = 2 * g + half;
                    let q4 = if half == 0 {
                        _mm256_and_si256(pbits, m4)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16(pbits, 4), m4)
                    };
                    let qy = _mm256_shuffle_epi8(
                        _mm256_loadu_si256(y.qs[ib * QK_K + 32 * c..].as_ptr() as *const __m256i),
                        pair,
                    );
                    let p16 = _mm256_maddubs_epi16(q4, qy);
                    let scale = _mm256_set1_epi16(scale_min_k4(&scales, c).0 as i16);
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(scale, interleave_pairs(p16)));
                }
            }
            let vd = _mm256_set1_ps(d);
            acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);
            let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];
            sumf -= dmin * k_scales_and_mins(&scales, bsums) as f32;
        }
        fold_lanes(acc, sumf)
    }
}

/// The Q5_K row dot on AVX2, adapted from llama.cpp's `ggml_vec_dot_q5_K_q8_K`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q5_k(row: &[u8], y: &Q8K) -> f32 {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let bytes = Quant::Q5K.block_bytes();
        let m4 = _mm256_set1_epi8(0xF);
        let zero = _mm256_setzero_si256();
        let pair = _mm256_loadu_si256(PAIR_MASK.as_ptr() as *const __m256i);
        let mut acc = _mm256_setzero_ps();
        let mut sumf = 0.0f32;
        for (ib, b) in row.chunks_exact(bytes).enumerate() {
            let scales: [u8; 12] = b[4..16].try_into().unwrap();
            let d = f16_at(b, 0) * y.d[ib];
            let dmin = f16_at(b, 2) * y.d[ib];
            let qh = _mm256_loadu_si256(b[16..].as_ptr() as *const __m256i);
            let mut sumi = _mm256_setzero_si256();
            for g in 0..4 {
                let bits = _mm256_loadu_si256(b[48 + 32 * g..].as_ptr() as *const __m256i);
                for half in 0..2 {
                    let c = 2 * g + half;
                    let nib = if half == 0 {
                        _mm256_and_si256(bits, m4)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4)
                    };
                    let high = _mm256_and_si256(qh, _mm256_set1_epi8((1u8 << c) as i8));
                    let sixteen =
                        _mm256_andnot_si256(_mm256_cmpeq_epi8(high, zero), _mm256_set1_epi8(16));
                    let q5 = _mm256_shuffle_epi8(_mm256_add_epi8(nib, sixteen), pair);
                    let qy = _mm256_shuffle_epi8(
                        _mm256_loadu_si256(y.qs[ib * QK_K + 32 * c..].as_ptr() as *const __m256i),
                        pair,
                    );
                    let p16 = _mm256_maddubs_epi16(q5, qy);
                    let scale = _mm256_set1_epi16(scale_min_k4(&scales, c).0 as i16);
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(scale, interleave_pairs(p16)));
                }
            }
            let vd = _mm256_set1_ps(d);
            acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);
            let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];
            sumf -= dmin * k_scales_and_mins(&scales, bsums) as f32;
        }
        fold_lanes(acc, sumf)
    }
}

/// The Q6_K row dot on AVX2, adapted from llama.cpp's `ggml_vec_dot_q6_K_q8_K`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q6_k(row: &[u8], y: &Q8K) -> f32 {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let bytes = Quant::Q6K.block_bytes();
        let m3 = _mm256_set1_epi8(3);
        let m15 = _mm256_set1_epi8(15);
        let pair = _mm256_loadu_si256(PAIR_MASK.as_ptr() as *const __m256i);
        let mut acc = _mm256_setzero_ps();
        let sumf = 0.0f32;
        for (ib, b) in row.chunks_exact(bytes).enumerate() {
            let d = f16_at(b, 208) * y.d[ib];
            let mut sumi = _mm256_setzero_si256();
            for h in 0..2 {
                let qh = _mm256_loadu_si256(b[128 + 32 * h..].as_ptr() as *const __m256i);
                let planes = [
                    _mm256_and_si256(qh, m3),
                    _mm256_and_si256(_mm256_srli_epi16(qh, 2), m3),
                    _mm256_and_si256(_mm256_srli_epi16(qh, 4), m3),
                    _mm256_and_si256(_mm256_srli_epi16(qh, 6), m3),
                ];
                for g in 0..4 {
                    let c = 4 * h + g;
                    let bits =
                        _mm256_loadu_si256(b[64 * h + 32 * (g % 2)..].as_ptr() as *const __m256i);
                    let nib = if g < 2 {
                        _mm256_and_si256(bits, m15)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16(bits, 4), m15)
                    };
                    let raw = _mm256_or_si256(nib, _mm256_slli_epi16(planes[g], 4));
                    let q6 = _mm256_sub_epi8(raw, _mm256_set1_epi8(32));
                    let pq6 = _mm256_shuffle_epi8(q6, pair);
                    let qy = _mm256_shuffle_epi8(
                        _mm256_loadu_si256(y.qs[ib * QK_K + 32 * c..].as_ptr() as *const __m256i),
                        pair,
                    );
                    let aq = _mm256_sign_epi8(pq6, pq6);
                    let sy = _mm256_sign_epi8(qy, pq6);
                    let p16 = _mm256_maddubs_epi16(aq, sy);
                    let pattern = _mm256_unpacklo_epi16(
                        _mm256_set1_epi16(b[192 + 2 * c] as i8 as i16),
                        _mm256_set1_epi16(b[193 + 2 * c] as i8 as i16),
                    );
                    sumi =
                        _mm256_add_epi32(sumi, _mm256_madd_epi16(pattern, interleave_pairs(p16)));
                }
            }
            let vd = _mm256_set1_ps(d);
            acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);
        }
        fold_lanes(acc, sumf)
    }
}

/// The Q8_0 row dot on AVX2, adapted from llama.cpp's `ggml_vec_dot_q8_0_q8_0`. The scalar path
/// keeps one running f32 over the 32-value blocks, so only the integer dot is vector: the float
/// multiply and add stay scalar and sequential, in block order.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_0(row: &[u8], y: &Q8_0Activations) -> f32 {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let bytes = Quant::Q8_0.block_bytes();
        let ones = _mm256_set1_epi16(1);
        let mut sumf = 0.0f32;
        for (ib, b) in row.chunks_exact(bytes).enumerate() {
            let qx = _mm256_loadu_si256(b[2..].as_ptr() as *const __m256i);
            let qy = _mm256_loadu_si256(y.qs[ib * QK8_0..].as_ptr() as *const __m256i);
            let aq = _mm256_sign_epi8(qx, qx);
            let sy = _mm256_sign_epi8(qy, qx);
            let dot = _mm256_maddubs_epi16(aq, sy);
            let sumi = hsum_float_8(_mm256_cvtepi32_ps(_mm256_madd_epi16(ones, dot)));
            let d = f16_at(b, 0) * y.d[ib].to_f32();
            sumf += sumi * d;
        }
        sumf
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::kernels::fixtures::f16_bytes;
    use crate::kernels::fixtures::q4_k_block;
    use crate::kernels::fixtures::q5_k_block;
    use crate::kernels::fixtures::q6_k_block;
    use crate::kernels::matmul::rows::quantize_q8_0;
    use crate::kernels::matmul::rows::quantize_q8_k;
    use crate::kernels::matmul::scalar;
    use crate::sampling::Rng;

    fn detected() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }

    fn skip() -> bool {
        if detected() {
            return false;
        }
        eprintln!("skipping: the CPU does not report avx2, fma and f16c together");
        true
    }

    fn byte(rng: &mut Rng) -> u8 {
        (rng.next_f64() * 256.0) as u8
    }

    fn value(rng: &mut Rng) -> f32 {
        ((rng.next_f64() * 2.0 - 1.0) * 3.0) as f32
    }

    fn activations(rng: &mut Rng, blocks: usize) -> Q8K {
        let x: Vec<f32> = (0..blocks * QK_K).map(|_| value(rng)).collect();
        quantize_q8_k(&x)
    }

    fn extreme_activations(qs: i8, d: f32, blocks: usize) -> Q8K {
        Q8K {
            d: vec![d; blocks],
            qs: vec![qs; blocks * QK_K],
            bsums: vec![qs as i32 * 16; blocks * QK_K / 16],
        }
    }

    fn q4_k_row(rng: &mut Rng, blocks: usize, scales: u8, d: f32, dmin: f32) -> Vec<u8> {
        let mut row = Vec::new();
        for _ in 0..blocks {
            row.extend_from_slice(&f16_bytes(d));
            row.extend_from_slice(&f16_bytes(dmin));
            row.extend((0..12).map(|_| scales).collect::<Vec<u8>>());
            row.extend((0..128).map(|_| byte(rng)).collect::<Vec<u8>>());
        }
        row
    }

    fn q5_k_row(rng: &mut Rng, blocks: usize, scales: u8, d: f32, dmin: f32) -> Vec<u8> {
        let mut row = Vec::new();
        for _ in 0..blocks {
            row.extend_from_slice(&f16_bytes(d));
            row.extend_from_slice(&f16_bytes(dmin));
            row.extend((0..12).map(|_| scales).collect::<Vec<u8>>());
            row.extend((0..32).map(|_| byte(rng)).collect::<Vec<u8>>());
            row.extend((0..128).map(|_| byte(rng)).collect::<Vec<u8>>());
        }
        row
    }

    fn q6_k_row(rng: &mut Rng, blocks: usize, d: f32) -> Vec<u8> {
        let mut row = Vec::new();
        for _ in 0..blocks {
            row.extend((0..192).map(|_| byte(rng)).collect::<Vec<u8>>());
            row.extend((0..16).map(|_| byte(rng)).collect::<Vec<u8>>());
            row.extend_from_slice(&f16_bytes(d));
        }
        row
    }

    fn q8_0_row(rng: &mut Rng, blocks: usize, d: f32) -> Vec<u8> {
        let mut row = Vec::new();
        for _ in 0..blocks {
            row.extend_from_slice(&f16_bytes(d));
            row.extend((0..32).map(|_| byte(rng)).collect::<Vec<u8>>());
        }
        row
    }

    #[test]
    fn q4_k_is_bit_identical_to_scalar() {
        if skip() {
            return;
        }
        let (bytes, _) = q4_k_block();
        let x: Vec<f32> = (0..256).map(|i| ((i % 13) as f32 - 6.0) * 0.37).collect();
        let q = quantize_q8_k(&x);
        assert_eq!(
            unsafe { q4_k(&bytes, &q) }.to_bits(),
            scalar::q4_k(&bytes, &q).to_bits()
        );

        for seed in [1u64, 2, 3, 4] {
            let mut rng = Rng::new(seed);
            for _ in 0..128 {
                let blocks = 1 + byte(&mut rng) as usize % 4;
                let scales = byte(&mut rng);
                let d = value(&mut rng);
                let dmin = value(&mut rng);
                let row = q4_k_row(&mut rng, blocks, scales, d, dmin);
                let q = activations(&mut rng, blocks);
                assert_eq!(
                    unsafe { q4_k(&row, &q) }.to_bits(),
                    scalar::q4_k(&row, &q).to_bits(),
                    "seed {seed}"
                );
            }
        }

        for blocks in [1, 3] {
            for scales in [0u8, 255] {
                for d in [0.0f32, 1.0, 65504.0] {
                    let row = q4_k_row(&mut Rng::new(9), blocks, scales, d, d);
                    for qs in [-127i8, 127] {
                        let q = extreme_activations(qs, d, blocks);
                        assert_eq!(
                            unsafe { q4_k(&row, &q) }.to_bits(),
                            scalar::q4_k(&row, &q).to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q5_k_is_bit_identical_to_scalar() {
        if skip() {
            return;
        }
        let (bytes, _) = q5_k_block();
        let x: Vec<f32> = (0..256).map(|i| ((i % 17) as f32 - 8.0) * 0.29).collect();
        let q = quantize_q8_k(&x);
        assert_eq!(
            unsafe { q5_k(&bytes, &q) }.to_bits(),
            scalar::q5_k(&bytes, &q).to_bits()
        );

        for seed in [1u64, 2, 3, 4] {
            let mut rng = Rng::new(seed);
            for _ in 0..128 {
                let blocks = 1 + byte(&mut rng) as usize % 4;
                let scales = byte(&mut rng);
                let d = value(&mut rng);
                let dmin = value(&mut rng);
                let row = q5_k_row(&mut rng, blocks, scales, d, dmin);
                let q = activations(&mut rng, blocks);
                assert_eq!(
                    unsafe { q5_k(&row, &q) }.to_bits(),
                    scalar::q5_k(&row, &q).to_bits(),
                    "seed {seed}"
                );
            }
        }

        for blocks in [1, 3] {
            for scales in [0u8, 255] {
                for d in [0.0f32, 1.0, 65504.0] {
                    let row = q5_k_row(&mut Rng::new(9), blocks, scales, d, d);
                    for qs in [-127i8, 127] {
                        let q = extreme_activations(qs, d, blocks);
                        assert_eq!(
                            unsafe { q5_k(&row, &q) }.to_bits(),
                            scalar::q5_k(&row, &q).to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn q6_k_is_bit_identical_to_scalar() {
        if skip() {
            return;
        }
        let (bytes, _) = q6_k_block();
        let x: Vec<f32> = (0..256).map(|i| ((i % 11) as f32 - 5.0) * 0.31).collect();
        let q = quantize_q8_k(&x);
        assert_eq!(
            unsafe { q6_k(&bytes, &q) }.to_bits(),
            scalar::q6_k(&bytes, &q).to_bits()
        );

        for seed in [1u64, 2, 3, 4] {
            let mut rng = Rng::new(seed);
            for _ in 0..128 {
                let blocks = 1 + byte(&mut rng) as usize % 4;
                let d = value(&mut rng);
                let row = q6_k_row(&mut rng, blocks, d);
                let q = activations(&mut rng, blocks);
                assert_eq!(
                    unsafe { q6_k(&row, &q) }.to_bits(),
                    scalar::q6_k(&row, &q).to_bits(),
                    "seed {seed}"
                );
            }
        }

        for blocks in [1, 3] {
            for d in [0.0f32, 1.0, 65504.0] {
                let row = q6_k_row(&mut Rng::new(9), blocks, d);
                for qs in [-127i8, 127] {
                    let q = extreme_activations(qs, d, blocks);
                    assert_eq!(
                        unsafe { q6_k(&row, &q) }.to_bits(),
                        scalar::q6_k(&row, &q).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn q8_0_is_bit_identical_to_scalar() {
        if skip() {
            return;
        }
        let d = 1.5f32;
        let row = q8_0_row(&mut Rng::new(5), 1, d);
        let x: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
        let q = quantize_q8_0(&x);
        assert_eq!(
            unsafe { q8_0(&row, &q) }.to_bits(),
            scalar::q8_0(&row, &q).to_bits()
        );

        for seed in [1u64, 2, 3, 4] {
            let mut rng = Rng::new(seed);
            for _ in 0..256 {
                let blocks = 1 + byte(&mut rng) as usize % 8;
                let d = value(&mut rng);
                let row = q8_0_row(&mut rng, blocks, d);
                let x: Vec<f32> = (0..blocks * QK8_0).map(|_| value(&mut rng)).collect();
                let q = quantize_q8_0(&x);
                assert_eq!(
                    unsafe { q8_0(&row, &q) }.to_bits(),
                    scalar::q8_0(&row, &q).to_bits(),
                    "seed {seed}"
                );
            }
        }

        for blocks in [1, 4] {
            for d in [0.0f32, 1.0, 65504.0] {
                let row = q8_0_row(&mut Rng::new(7), blocks, d);
                for qs in [-127i8, 127] {
                    let q = Q8_0Activations {
                        d: vec![half::f16::from_f32(d); blocks],
                        qs: vec![qs; blocks * QK8_0],
                    };
                    assert_eq!(
                        unsafe { q8_0(&row, &q) }.to_bits(),
                        scalar::q8_0(&row, &q).to_bits()
                    );
                }
            }
        }
    }
}
