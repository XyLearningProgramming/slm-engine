use crate::kernels::formats::f16_at;
use crate::kernels::formats::q6_int;
use crate::kernels::formats::scale_min_k4;
use crate::weights::Quant;

use super::rows::Q8_0Activations;
use super::rows::Q8K;
use super::rows::QK_K;
use super::rows::QK8_0;

pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    let mut sum = 0.0f32;
    for (&a, &b) in x.iter().zip(y) {
        sum += a * b;
    }
    sum
}

pub(super) fn dot_f32_bytes(x: &[f32], row: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (v, b) in x.iter().zip(row.as_chunks::<4>().0) {
        sum += v * f32::from_le_bytes(*b);
    }
    sum
}

fn q4_nibble(qs: &[u8], v: usize) -> i32 {
    let byte = qs[32 * (v / 64) + v % 32];
    if v % 64 < 32 {
        (byte & 0xF) as i32
    } else {
        (byte >> 4) as i32
    }
}

fn q5_value(qs: &[u8], qh: &[u8], v: usize) -> i32 {
    let p = v / 64;
    let w = v % 64;
    let nib = q4_nibble(qs, v);
    let mask = if w < 32 { 1 << (2 * p) } else { 2 << (2 * p) };
    nib + if qh[w % 32] & mask != 0 { 16 } else { 0 }
}

pub(super) fn k_scales_and_mins(scales: &[u8; 12], bsums: &[i16]) -> i32 {
    bsums
        .iter()
        .enumerate()
        .map(|(j, &sum)| sum as i32 * scale_min_k4(scales, j / 2).1)
        .sum()
}

/// The Q4_K row dot; its lanes follow llama.cpp's `ggml_vec_dot_q4_K_q8_K` AVX2 kernel, one lane
/// per four consecutive values of each 32-value sub-block.
pub(super) fn q4_k(row: &[u8], y: &Q8K) -> f32 {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    let blocks = y.d.len();
    for ib in 0..blocks {
        let b = &row[ib * Quant::Q4K.block_bytes()..][..Quant::Q4K.block_bytes()];
        let scales: &[u8; 12] = b[4..16].try_into().unwrap();
        let qs = &b[16..];
        let yqs = &y.qs[ib * QK_K..][..QK_K];
        let d = f16_at(b, 0) * y.d[ib];
        let dmin = f16_at(b, 2) * y.d[ib];

        let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];
        let mut aux32 = [0i32; 8];
        for j in 0..8 {
            let (scale, _) = scale_min_k4(scales, j);
            for g in 0..4 {
                let base = 32 * j + 8 * g;
                for l in 0..8 {
                    let product = yqs[base + l] as i32 * q4_nibble(qs, base + l);
                    aux32[2 * g + l / 4] += scale * product;
                }
            }
        }
        for (s, &a) in sums.iter_mut().zip(&aux32) {
            *s += d * a as f32;
        }
        sumf -= dmin * k_scales_and_mins(scales, bsums) as f32;
    }
    for &s in &sums {
        sumf += s;
    }
    sumf
}

/// The Q5_K row dot; its lanes follow llama.cpp's `ggml_vec_dot_q5_K_q8_K` AVX2 kernel, one lane
/// per four consecutive values of each 32-value sub-block.
pub(super) fn q5_k(row: &[u8], y: &Q8K) -> f32 {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    let blocks = y.d.len();
    for ib in 0..blocks {
        let b = &row[ib * Quant::Q5K.block_bytes()..][..Quant::Q5K.block_bytes()];
        let scales: &[u8; 12] = b[4..16].try_into().unwrap();
        let qh = &b[16..48];
        let qs = &b[48..];
        let yqs = &y.qs[ib * QK_K..][..QK_K];
        let d = f16_at(b, 0) * y.d[ib];
        let dmin = f16_at(b, 2) * y.d[ib];

        let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];
        let mut aux32 = [0i32; 8];
        for j in 0..8 {
            let (scale, _) = scale_min_k4(scales, j);
            for g in 0..4 {
                let base = 32 * j + 8 * g;
                for l in 0..8 {
                    let product = yqs[base + l] as i32 * q5_value(qs, qh, base + l);
                    aux32[2 * g + l / 4] += scale * product;
                }
            }
        }
        for (s, &a) in sums.iter_mut().zip(&aux32) {
            *s += d * a as f32;
        }
        sumf -= dmin * k_scales_and_mins(scales, bsums) as f32;
    }
    for &s in &sums {
        sumf += s;
    }
    sumf
}

/// The Q6_K row dot; its lanes follow llama.cpp's `ggml_vec_dot_q6_K_q8_K` AVX2 kernel: lane
/// `4 * (j % 2) + (v % 16) / 4` holds value `v` of 16-value sub-block `j`'s raw 6-bit products,
/// and lane k carries the -32 offset of sub-blocks 2k and 2k+1 through their block sums.
pub(super) fn q6_k(row: &[u8], y: &Q8K) -> f32 {
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;
    let blocks = y.d.len();
    for ib in 0..blocks {
        let b = &row[ib * Quant::Q6K.block_bytes()..][..Quant::Q6K.block_bytes()];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let sc = &b[192..208];
        let yqs = &y.qs[ib * QK_K..][..QK_K];
        let d = f16_at(b, 208) * y.d[ib];
        let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];

        let mut aux32 = [0i32; 8];
        for (j, &scale) in sc.iter().enumerate() {
            let group = 4 * (j % 2);
            for l in 0..16 {
                let v = 16 * j + l;
                let product = yqs[v] as i32 * (q6_int(ql, qh, v) + 32);
                aux32[group + l / 4] += scale as i8 as i32 * product;
            }
        }
        for (k, lane) in aux32.iter_mut().enumerate() {
            let offset = sc[2 * k] as i8 as i32 * bsums[2 * k] as i32
                + sc[2 * k + 1] as i8 as i32 * bsums[2 * k + 1] as i32;
            *lane -= 32 * offset;
        }
        for (s, &a) in sums.iter_mut().zip(&aux32) {
            *s += d * a as f32;
        }
    }
    for &s in &sums {
        sumf += s;
    }
    sumf
}

/// The Q8_0 row dot; its lanes follow llama.cpp's `ggml_vec_dot_q8_0_q8_0` AVX2 kernel: one lane
/// per four consecutive values of each 32-value block, accumulated across the blocks.
pub(super) fn q8_0(row: &[u8], y: &Q8_0Activations) -> f32 {
    let mut sums = [0.0f32; 8];
    let blocks = y.d.len();
    for ib in 0..blocks {
        let b = &row[ib * Quant::Q8_0.block_bytes()..][..Quant::Q8_0.block_bytes()];
        let d = f16_at(b, 0) * y.d[ib].to_f32();
        let mut aux32 = [0i32; 8];
        for j in 0..QK8_0 {
            aux32[j / 4] += (b[2 + j] as i8) as i32 * y.qs[ib * QK8_0 + j] as i32;
        }
        for (s, &a) in sums.iter_mut().zip(&aux32) {
            *s += d * a as f32;
        }
    }
    let mut sumf = 0.0f32;
    for &s in &sums {
        sumf += s;
    }
    sumf
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::fixtures::f16_bytes;
    use crate::kernels::fixtures::q4_k_block;
    use crate::kernels::fixtures::q5_k_block;
    use crate::kernels::fixtures::q6_k_block;
    use crate::kernels::matmul::rows::quantize_q8_0;
    use crate::kernels::matmul::rows::quantize_q8_k;

    #[test]
    fn dots_q4_k_against_dequantized_values() {
        let (bytes, weight) = q4_k_block();
        let x: Vec<f32> = (0..256).map(|i| ((i % 13) as f32 - 6.0) * 0.37).collect();
        let q = quantize_q8_k(&x);
        let act: Vec<f32> = q.qs.iter().map(|&v| v as f32 * q.d[0]).collect();
        let want: f64 = weight
            .iter()
            .zip(&act)
            .map(|(&w, &a)| w as f64 * a as f64)
            .sum();
        let got = q4_k(&bytes, &q);
        assert!(
            (got as f64 - want).abs() < 1e-3 + 1e-5 * want.abs(),
            "got {got}, want {want}"
        );
    }

    #[test]
    fn dots_q5_k_against_dequantized_values() {
        let (bytes, weight) = q5_k_block();
        let x: Vec<f32> = (0..256).map(|i| ((i % 17) as f32 - 8.0) * 0.29).collect();
        let q = quantize_q8_k(&x);
        let act: Vec<f32> = q.qs.iter().map(|&v| v as f32 * q.d[0]).collect();
        let want: f64 = weight
            .iter()
            .zip(&act)
            .map(|(&w, &a)| w as f64 * a as f64)
            .sum();
        let got = q5_k(&bytes, &q);
        assert!(
            (got as f64 - want).abs() < 1e-3 + 1e-5 * want.abs(),
            "got {got}, want {want}"
        );
    }

    #[test]
    fn dots_q6_k_against_dequantized_values() {
        let (bytes, weight) = q6_k_block();
        let x: Vec<f32> = (0..256).map(|i| ((i % 11) as f32 - 5.0) * 0.31).collect();
        let q = quantize_q8_k(&x);
        let act: Vec<f32> = q.qs.iter().map(|&v| v as f32 * q.d[0]).collect();
        let want: f64 = weight
            .iter()
            .zip(&act)
            .map(|(&w, &a)| w as f64 * a as f64)
            .sum();
        let got = q6_k(&bytes, &q);
        assert!(
            (got as f64 - want).abs() < 1e-3 + 1e-5 * want.abs(),
            "got {got}, want {want}"
        );
    }

    #[test]
    fn dots_q8_0_against_dequantized_values() {
        let d = 1.5f32;
        let qs: Vec<i8> = (0..32).map(|i| ((i * 5) % 29 - 14) as i8).collect();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16_bytes(d));
        for &v in &qs {
            bytes.push(v as u8);
        }
        let x: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.5).collect();
        let q = quantize_q8_0(&x);
        let act: Vec<f32> = q.qs.iter().map(|&v| q.d[0].to_f32() * v as f32).collect();
        let want: f64 = qs
            .iter()
            .zip(&act)
            .map(|(&w, &a)| (d * w as f32) as f64 * a as f64)
            .sum();
        let got = q8_0(&bytes, &q);
        assert!((got as f64 - want).abs() < 1e-3, "got {got}, want {want}");
    }
}
