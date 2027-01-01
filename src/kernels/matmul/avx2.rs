//! The AVX2 dots behind `kernels::matmul`. Everything here compiles only on x86_64, where the
//! intrinsics exist; the functions run only under `Isa::Avx2` (see `rows.rs`).
//!
//! The integer kernels follow llama.cpp's AVX2 kernels (commit 3aac6b71) exactly: one 32-bit
//! lane per four consecutive values of each 32-value chunk, no residue shuffles. The float
//! epilogue differs from llama.cpp so the scalar reference can reproduce the result bit for bit:
//! no fused multiply-add, the minimum term per super-block in scalar code, and the eight lanes
//! folded in lane order at the end.

use core::arch::x86_64::*;

use super::rows::BLOCK;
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

/// Broadcasts one 128-bit half into both lanes of a 256-bit vector, so one `maddubs` applies it
/// to two tokens' activations at once.
fn both_halves(v: __m128i) -> __m256i {
    // SAFETY: register permutation, no memory access.
    unsafe { _mm256_inserti128_si256(_mm256_castsi128_si256(v), v, 1) }
}

/// Places two 128-bit halves as the low and high lanes of one vector: the first token's values
/// in the low lane, the second's in the high lane.
fn pair_of(a: __m128i, b: __m128i) -> __m256i {
    // SAFETY: register permutation, no memory access.
    unsafe { _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1) }
}

/// The same placement for f32 lanes: `[a x4 | b x4]`, one scale per token.
fn pair_of_ps(a: __m128, b: __m128) -> __m256 {
    // SAFETY: register combination, no memory access.
    unsafe { _mm256_set_m128(b, a) }
}

/// Folds one token's eight lanes out of a pair's packed accumulators: `lo` holds this token's
/// lanes 0..3 in one half and the other token's in the other, `hi` the lanes 4..7 likewise.
fn fold_pair(lo: __m256, hi: __m256, second: bool, mut sumf: f32) -> f32 {
    let mut lanes_lo = [0.0f32; 8];
    let mut lanes_hi = [0.0f32; 8];
    // SAFETY: two 32-byte stores to writable memory.
    unsafe {
        _mm256_storeu_ps(lanes_lo.as_mut_ptr(), lo);
        _mm256_storeu_ps(lanes_hi.as_mut_ptr(), hi);
    }
    let o = if second { 4 } else { 0 };
    for l in 0..4 {
        sumf += lanes_lo[o + l];
    }
    for l in 0..4 {
        sumf += lanes_hi[o + l];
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

/// The weight minima are shared across the token tile. The 16 signed block sums times
/// six-bit minima fit exactly in i32, so their reduction order is immaterial.
#[target_feature(enable = "avx2")]
fn minimum_dot(mins: __m256i, sums: &[i16; 16]) -> i32 {
    // SAFETY: the array contains exactly one unaligned 256-bit vector.
    let sums = unsafe { _mm256_loadu_si256(sums.as_ptr().cast()) };
    let v = _mm256_madd_epi16(mins, sums);
    let halves = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let pairs = _mm_add_epi32(halves, _mm_shuffle_epi32(halves, 0x4e));
    _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_shuffle_epi32(pairs, 0xb1)))
}

/// The Q4_K multi-token dot on AVX2: each 64-value group's nibbles are split once and every
/// 16-value half is applied to a pair of tokens through the two 128-bit lanes, one `maddubs`
/// and one `madd` serving both tokens; the lanes and the epilogue are the per-token dot's.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q4_k_dots(row: &[u8], ys: &[Q8K], packed: &[i8], out: &mut [f32]) {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let tokens = ys.len();
        assert_eq!(out.len(), tokens);
        // Below four tokens the pair path does not pay yet (measured: parity at two and
        // three, a win from four); the per-token dots serve the smallest steps.
        if tokens < 4 {
            for (y, o) in ys.iter().zip(out) {
                *o = q4_k(row, y);
            }
            return;
        }
        if tokens % 2 == 1 {
            let last = tokens - 1;
            out[last] = q4_k(row, &ys[last]);
        }
        assert!(tokens <= BLOCK);
        let pairs = tokens / 2;
        let bytes = Quant::Q4K.block_bytes();
        let m4 = _mm256_set1_epi8(0xF);
        let mut sums_lo = [_mm256_setzero_ps(); BLOCK / 2];
        let mut sums_hi = [_mm256_setzero_ps(); BLOCK / 2];
        let mut sumf = [0.0f32; BLOCK];
        let blocks = ys.first().map_or(0, |y| y.d.len());
        let packed = packed.as_chunks::<32>().0;
        let mut acc_lo = [_mm256_setzero_si256(); BLOCK / 2];
        let mut acc_hi = [_mm256_setzero_si256(); BLOCK / 2];
        for ib in 0..blocks {
            let b = &row[ib * bytes..][..bytes];
            acc_lo[..pairs].fill(_mm256_setzero_si256());
            acc_hi[..pairs].fill(_mm256_setzero_si256());
            let scales: [u8; 12] = b[4..16].try_into().unwrap();
            let d_row = f16_at(b, 0);
            let dmin_row = f16_at(b, 2);
            let mins: [i16; 16] = std::array::from_fn(|i| scale_min_k4(&scales, i / 2).1 as i16);
            let mins = _mm256_loadu_si256(mins.as_ptr().cast());
            for j in 0..4 {
                let scale_l = _mm256_set1_epi16(scale_min_k4(&scales, 2 * j).0 as i16);
                let scale_h = _mm256_set1_epi16(scale_min_k4(&scales, 2 * j + 1).0 as i16);
                let q4bits = _mm256_loadu_si256(b[16 + 32 * j..].as_ptr() as *const __m256i);
                let q4l = _mm256_and_si256(q4bits, m4);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
                // The low and high nibbles use different scales. Sum their
                // integer products before updating each accumulator once.
                let wl0 = both_halves(_mm256_castsi256_si128(q4l));
                let wl1 = both_halves(_mm256_extracti128_si256(q4l, 1));
                let wh0 = both_halves(_mm256_castsi256_si128(q4h));
                let wh1 = both_halves(_mm256_extracti128_si256(q4h, 1));
                let start = (ib * QK_K / 16 + 4 * j) * pairs;
                let tile = &packed[start..][..4 * pairs];
                for p in 0..pairs {
                    let l0 = _mm256_loadu_si256(tile[p].as_ptr().cast());
                    let l1 = _mm256_loadu_si256(tile[pairs + p].as_ptr().cast());
                    let h0 = _mm256_loadu_si256(tile[2 * pairs + p].as_ptr().cast());
                    let h1 = _mm256_loadu_si256(tile[3 * pairs + p].as_ptr().cast());
                    let a0 = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(wl0, l0));
                    let a1 = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(wl1, l1));
                    let b0 = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(wh0, h0));
                    let b1 = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(wh1, h1));
                    acc_lo[p] = _mm256_add_epi32(acc_lo[p], _mm256_add_epi32(a0, b0));
                    acc_hi[p] = _mm256_add_epi32(acc_hi[p], _mm256_add_epi32(a1, b1));
                }
            }
            for p in 0..pairs {
                let a = &ys[2 * p];
                let b_tok = &ys[2 * p + 1];
                let d_ab = pair_of_ps(
                    _mm_set1_ps(d_row * a.d[ib]),
                    _mm_set1_ps(d_row * b_tok.d[ib]),
                );
                sums_lo[p] = _mm256_add_ps(
                    _mm256_mul_ps(d_ab, _mm256_cvtepi32_ps(acc_lo[p])),
                    sums_lo[p],
                );
                sums_hi[p] = _mm256_add_ps(
                    _mm256_mul_ps(d_ab, _mm256_cvtepi32_ps(acc_hi[p])),
                    sums_hi[p],
                );
                let bs_a = &a.bsums[ib * QK_K / 16..][..QK_K / 16];
                let bs_b = &b_tok.bsums[ib * QK_K / 16..][..QK_K / 16];
                let dmin_a = dmin_row * a.d[ib];
                let dmin_b = dmin_row * b_tok.d[ib];
                sumf[2 * p] -= dmin_a * minimum_dot(mins, bs_a.try_into().unwrap()) as f32;
                sumf[2 * p + 1] -= dmin_b * minimum_dot(mins, bs_b.try_into().unwrap()) as f32;
            }
        }
        for p in 0..pairs {
            out[2 * p] = fold_pair(sums_lo[p], sums_hi[p], false, sumf[2 * p]);
            out[2 * p + 1] = fold_pair(sums_lo[p], sums_hi[p], true, sumf[2 * p + 1]);
        }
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

/// The Q5_K multi-token dot on AVX2: each sub-block's 5-bit values are unpacked once and every
/// 16-value half is applied to a pair of tokens through the two 128-bit lanes, one `maddubs`
/// and one `madd` serving both tokens; the lanes and the epilogue are the per-token dot's.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q5_k_dots(row: &[u8], ys: &[Q8K], packed: &[i8], out: &mut [f32]) {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let tokens = ys.len();
        assert_eq!(out.len(), tokens);
        // Below four tokens the pair path does not pay yet (measured: parity at two and
        // three, a win from four); the per-token dots serve the smallest steps.
        if tokens < 4 {
            for (y, o) in ys.iter().zip(out) {
                *o = q5_k(row, y);
            }
            return;
        }
        if tokens % 2 == 1 {
            let last = tokens - 1;
            out[last] = q5_k(row, &ys[last]);
        }
        assert!(tokens <= BLOCK);
        let pairs = tokens / 2;
        let bytes = Quant::Q5K.block_bytes();
        let m4 = _mm256_set1_epi8(0xF);
        let mone = _mm256_set1_epi8(1);
        let zero = _mm256_setzero_si256();
        let mut sums_lo = [_mm256_setzero_ps(); BLOCK / 2];
        let mut sums_hi = [_mm256_setzero_ps(); BLOCK / 2];
        let mut sumf = [0.0f32; BLOCK];
        let blocks = ys.first().map_or(0, |y| y.d.len());
        let packed = packed.as_chunks::<32>().0;
        let mut acc_lo = [_mm256_setzero_si256(); BLOCK / 2];
        let mut acc_hi = [_mm256_setzero_si256(); BLOCK / 2];
        for ib in 0..blocks {
            let b = &row[ib * bytes..][..bytes];
            acc_lo[..pairs].fill(_mm256_setzero_si256());
            acc_hi[..pairs].fill(_mm256_setzero_si256());
            let scales: [u8; 12] = b[4..16].try_into().unwrap();
            let d_row = f16_at(b, 0);
            let dmin_row = f16_at(b, 2);
            let mins: [i16; 16] = std::array::from_fn(|i| scale_min_k4(&scales, i / 2).1 as i16);
            let mins = _mm256_loadu_si256(mins.as_ptr().cast());
            let hbits = _mm256_loadu_si256(b[16..].as_ptr() as *const __m256i);
            let mut hmask = mone;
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
                    let w0 = both_halves(_mm256_castsi256_si128(q5));
                    let w1 = both_halves(_mm256_extracti128_si256(q5, 1));
                    let g = (ib * QK_K + 64 * j + 32 * half) / 16;
                    for p in 0..pairs {
                        let pair0 =
                            _mm256_loadu_si256(packed[g * pairs + p].as_ptr() as *const __m256i);
                        let p16_0 = _mm256_madd_epi16(scale, _mm256_maddubs_epi16(w0, pair0));
                        acc_lo[p] = _mm256_add_epi32(acc_lo[p], p16_0);
                        let pair1 = _mm256_loadu_si256(
                            packed[(g + 1) * pairs + p].as_ptr() as *const __m256i
                        );
                        let p16_1 = _mm256_madd_epi16(scale, _mm256_maddubs_epi16(w1, pair1));
                        acc_hi[p] = _mm256_add_epi32(acc_hi[p], p16_1);
                    }
                }
            }
            for p in 0..pairs {
                let a = &ys[2 * p];
                let b_tok = &ys[2 * p + 1];
                let d_ab = pair_of_ps(
                    _mm_set1_ps(d_row * a.d[ib]),
                    _mm_set1_ps(d_row * b_tok.d[ib]),
                );
                sums_lo[p] = _mm256_add_ps(
                    _mm256_mul_ps(d_ab, _mm256_cvtepi32_ps(acc_lo[p])),
                    sums_lo[p],
                );
                sums_hi[p] = _mm256_add_ps(
                    _mm256_mul_ps(d_ab, _mm256_cvtepi32_ps(acc_hi[p])),
                    sums_hi[p],
                );
                let bs_a = &a.bsums[ib * QK_K / 16..][..QK_K / 16];
                let bs_b = &b_tok.bsums[ib * QK_K / 16..][..QK_K / 16];
                let dmin_a = dmin_row * a.d[ib];
                let dmin_b = dmin_row * b_tok.d[ib];
                sumf[2 * p] -= dmin_a * minimum_dot(mins, bs_a.try_into().unwrap()) as f32;
                sumf[2 * p + 1] -= dmin_b * minimum_dot(mins, bs_b.try_into().unwrap()) as f32;
            }
        }
        for p in 0..pairs {
            out[2 * p] = fold_pair(sums_lo[p], sums_hi[p], false, sumf[2 * p]);
            out[2 * p + 1] = fold_pair(sums_lo[p], sums_hi[p], true, sumf[2 * p + 1]);
        }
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

/// The Q6_K multi-token dot on AVX2: each 32-value group's 6-bit values are unpacked once and
/// every 16-value half is applied to a pair of tokens through the two 128-bit lanes, one
/// `maddubs` and one `madd` serving both tokens; the block-sum correction lands in the same
/// packed lanes, and the epilogue is the per-token dot's.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q6_k_dots(row: &[u8], ys: &[Q8K], packed: &[i8], out: &mut [f32]) {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let tokens = ys.len();
        assert_eq!(out.len(), tokens);
        // Below four tokens the pair path does not pay yet (measured: parity at two and
        // three, a win from four); the per-token dots serve the smallest steps.
        if tokens < 4 {
            for (y, o) in ys.iter().zip(out) {
                *o = q6_k(row, y);
            }
            return;
        }
        if tokens % 2 == 1 {
            let last = tokens - 1;
            out[last] = q6_k(row, &ys[last]);
        }
        assert!(tokens <= BLOCK);
        let pairs = tokens / 2;
        let bytes = Quant::Q6K.block_bytes();
        let m3 = _mm256_set1_epi8(3);
        let m15 = _mm256_set1_epi8(15);
        let mut sums_lo = [_mm256_setzero_ps(); BLOCK / 2];
        let mut sums_hi = [_mm256_setzero_ps(); BLOCK / 2];
        let blocks = ys.first().map_or(0, |y| y.d.len());
        let packed = packed.as_chunks::<32>().0;
        let mut acc_lo = [_mm256_setzero_si256(); BLOCK / 2];
        let mut acc_hi = [_mm256_setzero_si256(); BLOCK / 2];
        for ib in 0..blocks {
            let b = &row[ib * bytes..][..bytes];
            acc_lo[..pairs].fill(_mm256_setzero_si256());
            acc_hi[..pairs].fill(_mm256_setzero_si256());
            let d_row = f16_at(b, 208);
            let sc_lo = _mm256_castsi256_si128(_mm256_cvtepi8_epi16(_mm_loadl_epi64(
                b[192..].as_ptr() as *const __m128i,
            )));
            let sc_hi = _mm256_castsi256_si128(_mm256_cvtepi8_epi16(_mm_loadl_epi64(
                b[200..].as_ptr() as *const __m128i,
            )));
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
                    let scale_lo = _mm256_set1_epi16(b[192 + 8 * h + 2 * g] as i8 as i16);
                    let scale_hi = _mm256_set1_epi16(b[193 + 8 * h + 2 * g] as i8 as i16);
                    let w0 = both_halves(_mm256_castsi256_si128(q4[g]));
                    let w1 = both_halves(_mm256_extracti128_si256(q4[g], 1));
                    let grp = (ib * QK_K + 128 * h + 32 * g) / 16;
                    for p in 0..pairs {
                        let pair0 =
                            _mm256_loadu_si256(packed[grp * pairs + p].as_ptr() as *const __m256i);
                        let p16_0 = _mm256_madd_epi16(scale_lo, _mm256_maddubs_epi16(w0, pair0));
                        acc_lo[p] = _mm256_add_epi32(acc_lo[p], p16_0);
                        let pair1 = _mm256_loadu_si256(
                            packed[(grp + 1) * pairs + p].as_ptr() as *const __m256i
                        );
                        let p16_1 = _mm256_madd_epi16(scale_hi, _mm256_maddubs_epi16(w1, pair1));
                        acc_hi[p] = _mm256_add_epi32(acc_hi[p], p16_1);
                    }
                }
            }
            let sc_lo_b = both_halves(sc_lo);
            let sc_hi_b = both_halves(sc_hi);
            for p in 0..pairs {
                let a = &ys[2 * p];
                let b_tok = &ys[2 * p + 1];
                let bs_a_lo = _mm_loadu_si128(a.bsums[ib * QK_K / 16..].as_ptr() as *const __m128i);
                let bs_b_lo =
                    _mm_loadu_si128(b_tok.bsums[ib * QK_K / 16..].as_ptr() as *const __m128i);
                let corr_lo =
                    _mm256_slli_epi32(_mm256_madd_epi16(pair_of(bs_a_lo, bs_b_lo), sc_lo_b), 5);
                acc_lo[p] = _mm256_sub_epi32(acc_lo[p], corr_lo);
                let bs_a_hi =
                    _mm_loadu_si128(a.bsums[ib * QK_K / 16 + 8..].as_ptr() as *const __m128i);
                let bs_b_hi =
                    _mm_loadu_si128(b_tok.bsums[ib * QK_K / 16 + 8..].as_ptr() as *const __m128i);
                let corr_hi =
                    _mm256_slli_epi32(_mm256_madd_epi16(pair_of(bs_a_hi, bs_b_hi), sc_hi_b), 5);
                acc_hi[p] = _mm256_sub_epi32(acc_hi[p], corr_hi);
                let d_ab = pair_of_ps(
                    _mm_set1_ps(d_row * a.d[ib]),
                    _mm_set1_ps(d_row * b_tok.d[ib]),
                );
                sums_lo[p] = _mm256_add_ps(
                    _mm256_mul_ps(d_ab, _mm256_cvtepi32_ps(acc_lo[p])),
                    sums_lo[p],
                );
                sums_hi[p] = _mm256_add_ps(
                    _mm256_mul_ps(d_ab, _mm256_cvtepi32_ps(acc_hi[p])),
                    sums_hi[p],
                );
            }
        }
        for p in 0..pairs {
            out[2 * p] = fold_pair(sums_lo[p], sums_hi[p], false, 0.0);
            out[2 * p + 1] = fold_pair(sums_lo[p], sums_hi[p], true, 0.0);
        }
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

/// The Q8_0 multi-token dot on AVX2: each block's weight bytes are unpacked once and every
/// 16-value half is applied to a pair of tokens through the two 128-bit lanes, one `maddubs`
/// and one `madd` serving both tokens; the lanes and the epilogue are the per-token dot's.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn q8_0_dots(row: &[u8], ys: &[Q8_0Activations], packed: &[i8], out: &mut [f32]) {
    // SAFETY: called only under `Isa::Avx2`, where the CPU reports avx2, fma and f16c.
    unsafe {
        let tokens = ys.len();
        assert_eq!(out.len(), tokens);
        // Below four tokens the pair path does not pay yet (measured: parity at two and
        // three, a win from four); the per-token dots serve the smallest steps.
        if tokens < 4 {
            for (y, o) in ys.iter().zip(out) {
                *o = q8_0(row, y);
            }
            return;
        }
        if tokens % 2 == 1 {
            let last = tokens - 1;
            out[last] = q8_0(row, &ys[last]);
        }
        assert!(tokens <= BLOCK);
        let pairs = tokens / 2;
        let bytes = Quant::Q8_0.block_bytes();
        let ones = _mm256_set1_epi16(1);
        let mut sums_lo = [_mm256_setzero_ps(); BLOCK / 2];
        let mut sums_hi = [_mm256_setzero_ps(); BLOCK / 2];
        let blocks = ys.first().map_or(0, |y| y.d.len());
        let packed = packed.as_chunks::<32>().0;
        let mut acc_lo = [_mm256_setzero_si256(); BLOCK / 2];
        let mut acc_hi = [_mm256_setzero_si256(); BLOCK / 2];
        for ib in 0..blocks {
            let b = &row[ib * bytes..][..bytes];
            acc_lo[..pairs].fill(_mm256_setzero_si256());
            acc_hi[..pairs].fill(_mm256_setzero_si256());
            let d_row = f16_at(b, 0);
            for half in 0..2 {
                let qx = _mm_loadu_si128(b[2 + 16 * half..].as_ptr() as *const __m128i);
                let aq = _mm_sign_epi8(qx, qx);
                let w2 = both_halves(aq);
                let s2 = both_halves(qx);
                let grp = ib * 2 + half;
                for p in 0..pairs {
                    let pair0 =
                        _mm256_loadu_si256(packed[grp * pairs + p].as_ptr() as *const __m256i);
                    let y2 = _mm256_sign_epi8(pair0, s2);
                    let p16 = _mm256_madd_epi16(ones, _mm256_maddubs_epi16(w2, y2));
                    if half == 0 {
                        acc_lo[p] = _mm256_add_epi32(acc_lo[p], p16);
                    } else {
                        acc_hi[p] = _mm256_add_epi32(acc_hi[p], p16);
                    }
                }
            }
            for p in 0..pairs {
                let a = &ys[2 * p];
                let b_tok = &ys[2 * p + 1];
                let d_ab = pair_of_ps(
                    _mm_set1_ps(d_row * a.d[ib].to_f32()),
                    _mm_set1_ps(d_row * b_tok.d[ib].to_f32()),
                );
                sums_lo[p] = _mm256_add_ps(
                    _mm256_mul_ps(d_ab, _mm256_cvtepi32_ps(acc_lo[p])),
                    sums_lo[p],
                );
                sums_hi[p] = _mm256_add_ps(
                    _mm256_mul_ps(d_ab, _mm256_cvtepi32_ps(acc_hi[p])),
                    sums_hi[p],
                );
            }
        }
        for p in 0..pairs {
            out[2 * p] = fold_pair(sums_lo[p], sums_hi[p], false, 0.0);
            out[2 * p + 1] = fold_pair(sums_lo[p], sums_hi[p], true, 0.0);
        }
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

    const TOKEN_COUNTS: [usize; 20] = [
        2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 31, 32, 33, 63, 64, 65, 66, 67, 68, 425,
    ];
    const BLOCK_COUNTS: [usize; 3] = [4, 6, 12];

    #[test]
    fn q4_k_dots_are_bit_identical_across_variants_and_tokens() {
        if skip() {
            return;
        }
        for blocks in BLOCK_COUNTS {
            let mut rng = Rng::new(501 + blocks as u64);
            let d = value(&mut rng);
            let dmin = value(&mut rng);
            let mut row = q4_k_row(&mut rng, blocks, 0, d, dmin);
            // Different scales catch swapped low and high nibble contributions.
            for block in row.as_chunks_mut::<{ Quant::Q4K.block_bytes() }>().0 {
                for scale in &mut block[4..16] {
                    *scale = byte(&mut rng);
                }
            }
            for tokens in TOKEN_COUNTS {
                let ys: Vec<Q8K> = (0..tokens).map(|_| activations(&mut rng, blocks)).collect();
                let mut avx = vec![0.0f32; tokens];
                for (chunk, out) in ys.chunks(BLOCK).zip(avx.chunks_mut(BLOCK)) {
                    let packed = crate::kernels::matmul::rows::pack_pairs(chunk);
                    unsafe { q4_k_dots(&row, chunk, &packed, out) };
                }
                let mut sca = vec![0.0f32; tokens];
                scalar::q4_k_dots(&row, &ys, &mut sca);
                for t in 0..tokens {
                    assert_eq!(
                        avx[t].to_bits(),
                        scalar::q4_k(&row, &ys[t]).to_bits(),
                        "blocks {blocks} tokens {tokens} token {t}"
                    );
                    assert_eq!(avx[t].to_bits(), sca[t].to_bits());
                }
            }
        }
    }

    #[test]
    fn q5_k_dots_are_bit_identical_across_variants_and_tokens() {
        if skip() {
            return;
        }
        for blocks in BLOCK_COUNTS {
            let mut rng = Rng::new(602 + blocks as u64);
            let scales = byte(&mut rng);
            let d = value(&mut rng);
            let dmin = value(&mut rng);
            let row = q5_k_row(&mut rng, blocks, scales, d, dmin);
            for tokens in TOKEN_COUNTS {
                let ys: Vec<Q8K> = (0..tokens).map(|_| activations(&mut rng, blocks)).collect();
                let mut avx = vec![0.0f32; tokens];
                for (chunk, out) in ys.chunks(BLOCK).zip(avx.chunks_mut(BLOCK)) {
                    let packed = crate::kernels::matmul::rows::pack_pairs(chunk);
                    unsafe { q5_k_dots(&row, chunk, &packed, out) };
                }
                let mut sca = vec![0.0f32; tokens];
                scalar::q5_k_dots(&row, &ys, &mut sca);
                for t in 0..tokens {
                    assert_eq!(
                        avx[t].to_bits(),
                        scalar::q5_k(&row, &ys[t]).to_bits(),
                        "blocks {blocks} tokens {tokens} token {t}"
                    );
                    assert_eq!(avx[t].to_bits(), sca[t].to_bits());
                }
            }
        }
    }

    #[test]
    fn q6_k_dots_are_bit_identical_across_variants_and_tokens() {
        if skip() {
            return;
        }
        for blocks in BLOCK_COUNTS {
            let mut rng = Rng::new(703 + blocks as u64);
            let d = value(&mut rng);
            let row = q6_k_row(&mut rng, blocks, d);
            for tokens in TOKEN_COUNTS {
                let ys: Vec<Q8K> = (0..tokens).map(|_| activations(&mut rng, blocks)).collect();
                let mut avx = vec![0.0f32; tokens];
                for (chunk, out) in ys.chunks(BLOCK).zip(avx.chunks_mut(BLOCK)) {
                    let packed = crate::kernels::matmul::rows::pack_pairs(chunk);
                    unsafe { q6_k_dots(&row, chunk, &packed, out) };
                }
                let mut sca = vec![0.0f32; tokens];
                scalar::q6_k_dots(&row, &ys, &mut sca);
                for t in 0..tokens {
                    assert_eq!(
                        avx[t].to_bits(),
                        scalar::q6_k(&row, &ys[t]).to_bits(),
                        "blocks {blocks} tokens {tokens} token {t}"
                    );
                    assert_eq!(avx[t].to_bits(), sca[t].to_bits());
                }
            }
        }
    }

    #[test]
    fn q8_0_dots_are_bit_identical_across_variants_and_tokens() {
        if skip() {
            return;
        }
        for blocks in BLOCK_COUNTS {
            let mut rng = Rng::new(804 + blocks as u64);
            let d = value(&mut rng);
            let row = q8_0_row(&mut rng, blocks, d);
            for tokens in TOKEN_COUNTS {
                let ys: Vec<Q8_0Activations> = (0..tokens)
                    .map(|_| {
                        let x: Vec<f32> = (0..blocks * QK8_0).map(|_| value(&mut rng)).collect();
                        quantize_q8_0(&x)
                    })
                    .collect();
                let mut avx = vec![0.0f32; tokens];
                for (chunk, out) in ys.chunks(BLOCK).zip(avx.chunks_mut(BLOCK)) {
                    let packed = crate::kernels::matmul::rows::pack_pairs(chunk);
                    unsafe { q8_0_dots(&row, chunk, &packed, out) };
                }
                let mut sca = vec![0.0f32; tokens];
                scalar::q8_0_dots(&row, &ys, &mut sca);
                for t in 0..tokens {
                    assert_eq!(
                        avx[t].to_bits(),
                        scalar::q8_0(&row, &ys[t]).to_bits(),
                        "blocks {blocks} tokens {tokens} token {t}"
                    );
                    assert_eq!(avx[t].to_bits(), sca[t].to_bits());
                }
            }
        }
    }
}
