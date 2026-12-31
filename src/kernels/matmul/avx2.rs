//! The AVX2 dots behind `kernels::matmul`. Everything here compiles only on x86_64, where the
//! intrinsics exist; the functions run only under `Isa::Avx2` (see `rows.rs`).
//!
//! The integer kernels follow llama.cpp's AVX2 kernels (commit 3aac6b71) exactly: one 32-bit
//! lane per four consecutive values of each 32-value chunk, no residue shuffles. The float
//! epilogue differs from llama.cpp so the scalar reference can reproduce the result bit for bit:
//! no fused multiply-add, the minimum term per super-block in scalar code, and the eight lanes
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

/// The Q4_K row dot on AVX2, llama.cpp's `ggml_vec_dot_q4_K_q8_K`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q4_k(row: &[u8], y: &Q8K) -> f32 {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let bytes = Quant::Q4K.block_bytes();
        let m4 = _mm256_set1_epi8(0xF);
        let mut acc = _mm256_setzero_ps();
        let mut sumf = 0.0f32;
        for (ib, b) in row.chunks_exact(bytes).enumerate() {
            let scales: [u8; 12] = b[4..16].try_into().unwrap();
            let d = f16_at(b, 0) * y.d[ib];
            let dmin = f16_at(b, 2) * y.d[ib];
            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let scale_l = _mm256_set1_epi16(scale_min_k4(&scales, 2 * j).0 as i16);
                let scale_h = _mm256_set1_epi16(scale_min_k4(&scales, 2 * j + 1).0 as i16);
                let q4bits = _mm256_loadu_si256(b[16 + 32 * j..].as_ptr() as *const __m256i);
                let q4l = _mm256_and_si256(q4bits, m4);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                let q8l = _mm256_loadu_si256(y.qs[ib * QK_K + 64 * j..].as_ptr() as *const __m256i);
                let p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, q8l));
                let q8h =
                    _mm256_loadu_si256(y.qs[ib * QK_K + 64 * j + 32..].as_ptr() as *const __m256i);
                let p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, q8h));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
            }
            let vd = _mm256_set1_ps(d);
            acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);
            let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];
            sumf -= dmin * k_scales_and_mins(&scales, bsums) as f32;
        }
        fold_lanes(acc, sumf)
    }
}

/// The Q5_K row dot on AVX2, llama.cpp's `ggml_vec_dot_q5_K_q8_K`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q5_k(row: &[u8], y: &Q8K) -> f32 {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let bytes = Quant::Q5K.block_bytes();
        let m4 = _mm256_set1_epi8(0xF);
        let mone = _mm256_set1_epi8(1);
        let zero = _mm256_setzero_si256();
        let mut acc = _mm256_setzero_ps();
        let mut sumf = 0.0f32;
        for (ib, b) in row.chunks_exact(bytes).enumerate() {
            let scales: [u8; 12] = b[4..16].try_into().unwrap();
            let d = f16_at(b, 0) * y.d[ib];
            let dmin = f16_at(b, 2) * y.d[ib];
            let hbits = _mm256_loadu_si256(b[16..].as_ptr() as *const __m256i);
            let mut hmask = mone;
            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let q5bits = _mm256_loadu_si256(b[48 + 32 * j..].as_ptr() as *const __m256i);
                for half in 0..2 {
                    let scale = _mm256_set1_epi16(scale_min_k4(&scales, 2 * j + half).0 as i16);
                    let nib = if half == 0 {
                        _mm256_and_si256(q5bits, m4)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4)
                    };
                    // llama.cpp's ((hbits & hmask) >> bit) << 4, as the byte value it produces
                    let high = _mm256_and_si256(hbits, hmask);
                    let sixteen =
                        _mm256_andnot_si256(_mm256_cmpeq_epi8(high, zero), _mm256_set1_epi8(16));
                    let q5 = _mm256_add_epi8(nib, sixteen);
                    hmask = _mm256_slli_epi16(hmask, 1);
                    let q8 = _mm256_loadu_si256(
                        y.qs[ib * QK_K + 64 * j + 32 * half..].as_ptr() as *const __m256i
                    );
                    let p16 = _mm256_madd_epi16(scale, _mm256_maddubs_epi16(q5, q8));
                    sumi = _mm256_add_epi32(sumi, p16);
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

/// The Q6_K row dot on AVX2, llama.cpp's `ggml_vec_dot_q6_K_q8_K`: the values enter as raw 6-bit
/// integers and the -32 offset is carried by the block sums of the activations.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q6_k(row: &[u8], y: &Q8K) -> f32 {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let bytes = Quant::Q6K.block_bytes();
        let m3 = _mm256_set1_epi8(3);
        let m15 = _mm256_set1_epi8(15);
        let mut acc = _mm256_setzero_ps();
        for (ib, b) in row.chunks_exact(bytes).enumerate() {
            let d = f16_at(b, 208) * y.d[ib];
            let scales = _mm_loadu_si128(b[192..].as_ptr() as *const __m128i);
            let scales_16 = _mm256_cvtepi8_epi16(scales);
            let mut sumi = _mm256_setzero_si256();
            for h in 0..2 {
                let q4bits1 = _mm256_loadu_si256(b[64 * h..].as_ptr() as *const __m256i);
                let q4bits2 = _mm256_loadu_si256(b[64 * h + 32..].as_ptr() as *const __m256i);
                let q4bits_h = _mm256_loadu_si256(b[128 + 32 * h..].as_ptr() as *const __m256i);
                let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
                let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(12)), 2);
                let q4h_2 = _mm256_and_si256(q4bits_h, _mm256_set1_epi8(48));
                let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(-64)), 2);
                let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                let q4_2 =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                let q4_3 =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
                let q4 = [q4_0, q4_1, q4_2, q4_3];
                for g in 0..4 {
                    let lo = _mm_set1_epi8(b[192 + 8 * h + 2 * g] as i8);
                    let hi = _mm_set1_epi8(b[193 + 8 * h + 2 * g] as i8);
                    let scale = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(lo, hi));
                    let q8 = _mm256_loadu_si256(
                        y.qs[ib * QK_K + 128 * h + 32 * g..].as_ptr() as *const __m256i
                    );
                    let p16 = _mm256_madd_epi16(scale, _mm256_maddubs_epi16(q4[g], q8));
                    sumi = _mm256_add_epi32(sumi, p16);
                }
            }
            let q8sums = _mm256_loadu_si256(y.bsums[ib * QK_K / 16..].as_ptr() as *const __m256i);
            let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            sumi = _mm256_sub_epi32(sumi, q8sclsub);
            let vd = _mm256_set1_ps(d);
            acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);
        }
        fold_lanes(acc, 0.0)
    }
}

/// The Q8_0 row dot on AVX2, llama.cpp's `ggml_vec_dot_q8_0_q8_0`.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_0(row: &[u8], y: &Q8_0Activations) -> f32 {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let bytes = Quant::Q8_0.block_bytes();
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for (ib, b) in row.chunks_exact(bytes).enumerate() {
            let qx = _mm256_loadu_si256(b[2..].as_ptr() as *const __m256i);
            let qy = _mm256_loadu_si256(y.qs[ib * QK8_0..].as_ptr() as *const __m256i);
            let aq = _mm256_sign_epi8(qx, qx);
            let sy = _mm256_sign_epi8(qy, qx);
            let q = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, _mm256_maddubs_epi16(aq, sy)));
            let d = _mm256_set1_ps(f16_at(b, 0) * y.d[ib].to_f32());
            acc = _mm256_add_ps(_mm256_mul_ps(d, q), acc);
        }
        fold_lanes(acc, 0.0)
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
            bsums: vec![qs as i16 * 16; blocks * QK_K / 16],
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
