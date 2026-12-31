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

fn fold_dots(out: &mut [f32], sums: &[[f32; 8]], sumf: &[f32]) {
    for ((o, lanes), &total) in out.iter_mut().zip(sums).zip(sumf) {
        let mut sum = total;
        for &s in lanes {
            sum += s;
        }
        *o = sum;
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

/// The Q4_K multi-token dot: the row's nibbles and scales are unpacked once per super-block and
/// applied to every token's activations; the lanes and the epilogue are the per-token dot's, so
/// each output equals it bit for bit.
pub(super) fn q4_k_dots(row: &[u8], ys: &[Q8K], out: &mut [f32]) {
    assert_eq!(out.len(), ys.len());
    let mut sums = vec![[0.0f32; 8]; ys.len()];
    let mut sumf = vec![0.0f32; ys.len()];
    let blocks = ys.first().map_or(0, |y| y.d.len());
    let mut nibbles = [0i32; QK_K];
    for ib in 0..blocks {
        let b = &row[ib * Quant::Q4K.block_bytes()..][..Quant::Q4K.block_bytes()];
        let scales: &[u8; 12] = b[4..16].try_into().unwrap();
        let qs = &b[16..];
        let sub_scales: [i32; 8] = std::array::from_fn(|j| scale_min_k4(scales, j).0);
        for (v, nibble) in nibbles.iter_mut().enumerate() {
            *nibble = q4_nibble(qs, v);
        }
        for (t, y) in ys.iter().enumerate() {
            let yqs = &y.qs[ib * QK_K..][..QK_K];
            let d = f16_at(b, 0) * y.d[ib];
            let dmin = f16_at(b, 2) * y.d[ib];
            let mut aux32 = [0i32; 8];
            for (j, &scale) in sub_scales.iter().enumerate() {
                for g in 0..4 {
                    let base = 32 * j + 8 * g;
                    for l in 0..8 {
                        let product = yqs[base + l] as i32 * nibbles[base + l];
                        aux32[2 * g + l / 4] += scale * product;
                    }
                }
            }
            for (s, &a) in sums[t].iter_mut().zip(&aux32) {
                *s += d * a as f32;
            }
            let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];
            sumf[t] -= dmin * k_scales_and_mins(scales, bsums) as f32;
        }
    }
    fold_dots(out, &sums, &sumf);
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

/// The Q5_K multi-token dot: the row's values and scales are unpacked once per super-block and
/// applied to every token's activations; the lanes and the epilogue are the per-token dot's.
pub(super) fn q5_k_dots(row: &[u8], ys: &[Q8K], out: &mut [f32]) {
    assert_eq!(out.len(), ys.len());
    let mut sums = vec![[0.0f32; 8]; ys.len()];
    let mut sumf = vec![0.0f32; ys.len()];
    let blocks = ys.first().map_or(0, |y| y.d.len());
    let mut values = [0i32; QK_K];
    for ib in 0..blocks {
        let b = &row[ib * Quant::Q5K.block_bytes()..][..Quant::Q5K.block_bytes()];
        let scales: &[u8; 12] = b[4..16].try_into().unwrap();
        let qh = &b[16..48];
        let qs = &b[48..];
        let sub_scales: [i32; 8] = std::array::from_fn(|j| scale_min_k4(scales, j).0);
        for (v, value) in values.iter_mut().enumerate() {
            *value = q5_value(qs, qh, v);
        }
        for (t, y) in ys.iter().enumerate() {
            let yqs = &y.qs[ib * QK_K..][..QK_K];
            let d = f16_at(b, 0) * y.d[ib];
            let dmin = f16_at(b, 2) * y.d[ib];
            let mut aux32 = [0i32; 8];
            for (j, &scale) in sub_scales.iter().enumerate() {
                for g in 0..4 {
                    let base = 32 * j + 8 * g;
                    for l in 0..8 {
                        let product = yqs[base + l] as i32 * values[base + l];
                        aux32[2 * g + l / 4] += scale * product;
                    }
                }
            }
            for (s, &a) in sums[t].iter_mut().zip(&aux32) {
                *s += d * a as f32;
            }
            let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];
            sumf[t] -= dmin * k_scales_and_mins(scales, bsums) as f32;
        }
    }
    fold_dots(out, &sums, &sumf);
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

/// The Q6_K multi-token dot: the row's 6-bit values and scales are unpacked once per super-block
/// and applied to every token's activations; the lanes and the epilogue are the per-token dot's.
pub(super) fn q6_k_dots(row: &[u8], ys: &[Q8K], out: &mut [f32]) {
    assert_eq!(out.len(), ys.len());
    let mut sums = vec![[0.0f32; 8]; ys.len()];
    let sumf = vec![0.0f32; ys.len()];
    let blocks = ys.first().map_or(0, |y| y.d.len());
    let mut raw = [0i32; QK_K];
    for ib in 0..blocks {
        let b = &row[ib * Quant::Q6K.block_bytes()..][..Quant::Q6K.block_bytes()];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let sc = &b[192..208];
        let scales: [i32; 16] = std::array::from_fn(|j| sc[j] as i8 as i32);
        for (v, value) in raw.iter_mut().enumerate() {
            *value = q6_int(ql, qh, v) + 32;
        }
        for (t, y) in ys.iter().enumerate() {
            let yqs = &y.qs[ib * QK_K..][..QK_K];
            let d = f16_at(b, 208) * y.d[ib];
            let bsums = &y.bsums[ib * QK_K / 16..][..QK_K / 16];
            let mut aux32 = [0i32; 8];
            for (j, &scale) in scales.iter().enumerate() {
                let group = 4 * (j % 2);
                for l in 0..16 {
                    let v = 16 * j + l;
                    let product = yqs[v] as i32 * raw[v];
                    aux32[group + l / 4] += scale * product;
                }
            }
            for (k, lane) in aux32.iter_mut().enumerate() {
                let offset = scales[2 * k] * bsums[2 * k] as i32
                    + scales[2 * k + 1] * bsums[2 * k + 1] as i32;
                *lane -= 32 * offset;
            }
            for (s, &a) in sums[t].iter_mut().zip(&aux32) {
                *s += d * a as f32;
            }
        }
    }
    fold_dots(out, &sums, &sumf);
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

/// The Q8_0 multi-token dot: the row's weights are unpacked once per block and applied to every
/// token's activations; the lanes and the epilogue are the per-token dot's.
pub(super) fn q8_0_dots(row: &[u8], ys: &[Q8_0Activations], out: &mut [f32]) {
    assert_eq!(out.len(), ys.len());
    let mut sums = vec![[0.0f32; 8]; ys.len()];
    let sumf = vec![0.0f32; ys.len()];
    let blocks = ys.first().map_or(0, |y| y.d.len());
    let mut weights = [0i32; QK8_0];
    for ib in 0..blocks {
        let b = &row[ib * Quant::Q8_0.block_bytes()..][..Quant::Q8_0.block_bytes()];
        let d_row = f16_at(b, 0);
        for (j, weight) in weights.iter_mut().enumerate() {
            *weight = (b[2 + j] as i8) as i32;
        }
        for (t, y) in ys.iter().enumerate() {
            let d = d_row * y.d[ib].to_f32();
            let mut aux32 = [0i32; 8];
            for j in 0..QK8_0 {
                aux32[j / 4] += weights[j] * y.qs[ib * QK8_0 + j] as i32;
            }
            for (s, &a) in sums[t].iter_mut().zip(&aux32) {
                *s += d * a as f32;
            }
        }
    }
    fold_dots(out, &sums, &sumf);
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
    use crate::sampling::Rng;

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

    const TOKEN_COUNTS: [usize; 14] = [2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 31, 32, 33, 425];
    const BLOCK_COUNTS: [usize; 3] = [4, 6, 12];

    #[test]
    fn q4_k_dots_equal_the_per_token_dots() {
        for blocks in BLOCK_COUNTS {
            let mut rng = Rng::new(101 + blocks as u64);
            let scales = byte(&mut rng);
            let d = value(&mut rng);
            let dmin = value(&mut rng);
            let row = q4_k_row(&mut rng, blocks, scales, d, dmin);
            for tokens in TOKEN_COUNTS {
                let ys: Vec<Q8K> = (0..tokens).map(|_| activations(&mut rng, blocks)).collect();
                let mut multi = vec![0.0f32; tokens];
                q4_k_dots(&row, &ys, &mut multi);
                for (t, y) in ys.iter().enumerate() {
                    assert_eq!(
                        multi[t].to_bits(),
                        q4_k(&row, y).to_bits(),
                        "blocks {blocks} tokens {tokens} token {t}"
                    );
                }
            }
        }
    }

    #[test]
    fn q5_k_dots_equal_the_per_token_dots() {
        for blocks in BLOCK_COUNTS {
            let mut rng = Rng::new(202 + blocks as u64);
            let scales = byte(&mut rng);
            let d = value(&mut rng);
            let dmin = value(&mut rng);
            let row = q5_k_row(&mut rng, blocks, scales, d, dmin);
            for tokens in TOKEN_COUNTS {
                let ys: Vec<Q8K> = (0..tokens).map(|_| activations(&mut rng, blocks)).collect();
                let mut multi = vec![0.0f32; tokens];
                q5_k_dots(&row, &ys, &mut multi);
                for (t, y) in ys.iter().enumerate() {
                    assert_eq!(
                        multi[t].to_bits(),
                        q5_k(&row, y).to_bits(),
                        "blocks {blocks} tokens {tokens} token {t}"
                    );
                }
            }
        }
    }

    #[test]
    fn q6_k_dots_equal_the_per_token_dots() {
        for blocks in BLOCK_COUNTS {
            let mut rng = Rng::new(303 + blocks as u64);
            let d = value(&mut rng);
            let row = q6_k_row(&mut rng, blocks, d);
            for tokens in TOKEN_COUNTS {
                let ys: Vec<Q8K> = (0..tokens).map(|_| activations(&mut rng, blocks)).collect();
                let mut multi = vec![0.0f32; tokens];
                q6_k_dots(&row, &ys, &mut multi);
                for (t, y) in ys.iter().enumerate() {
                    assert_eq!(
                        multi[t].to_bits(),
                        q6_k(&row, y).to_bits(),
                        "blocks {blocks} tokens {tokens} token {t}"
                    );
                }
            }
        }
    }

    #[test]
    fn q8_0_dots_equal_the_per_token_dots() {
        for blocks in BLOCK_COUNTS {
            let mut rng = Rng::new(404 + blocks as u64);
            let d = value(&mut rng);
            let row = q8_0_row(&mut rng, blocks, d);
            for tokens in TOKEN_COUNTS {
                let ys: Vec<Q8_0Activations> = (0..tokens)
                    .map(|_| {
                        let x: Vec<f32> = (0..blocks * QK8_0).map(|_| value(&mut rng)).collect();
                        quantize_q8_0(&x)
                    })
                    .collect();
                let mut multi = vec![0.0f32; tokens];
                q8_0_dots(&row, &ys, &mut multi);
                for (t, y) in ys.iter().enumerate() {
                    assert_eq!(
                        multi[t].to_bits(),
                        q8_0(&row, y).to_bits(),
                        "blocks {blocks} tokens {tokens} token {t}"
                    );
                }
            }
        }
    }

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
