use super::formats::Q4K;
use super::formats::Q5K;
use super::formats::Q6K;
use super::formats::Q8_0;
use super::formats::f16_at;
use super::formats::q6_int;
use super::formats::scale_min_k4;
use crate::kernels::count;
use crate::kernels::for_pieces;
use crate::weights::Quant;
use crate::weights::Tensor;
use half::f16;

const QK_K: usize = 256;
const QK8_0: usize = 32;

/// `out[tokens][out_dim]` is `x[tokens][in_dim]` times the weight rows: each token's activations are
/// rounded once, and every weight row is read once for all the tokens.
pub fn matmul(out: &mut [f32], x: &[f32], tokens: usize, weight: &Tensor) {
    let in_dim = weight.in_dim();
    let out_dim = weight.out_dim();
    assert_eq!(
        x.len(),
        tokens * in_dim,
        "x holds {} values, not {tokens} tokens of {in_dim}",
        x.len()
    );
    assert_eq!(
        out.len(),
        tokens * out_dim,
        "out holds {} values, not {tokens} tokens of {out_dim}",
        out.len()
    );
    match weight.format() {
        Quant::F32 => {
            for (o, row) in weight.rows().enumerate() {
                for t in 0..tokens {
                    out[t * out_dim + o] = dot_f32_bytes(&x[t * in_dim..][..in_dim], row);
                }
            }
        }
        Quant::Q8_0 => matmul_quantized::<Q8_0>(out, x, tokens, weight),
        Quant::Q4K => matmul_quantized::<Q4K>(out, x, tokens, weight),
        Quant::Q5K => matmul_quantized::<Q5K>(out, x, tokens, weight),
        Quant::Q6K => matmul_quantized::<Q6K>(out, x, tokens, weight),
    }
}

trait RowDot {
    const BLOCK_BYTES: usize;
    type Activations: Sync;

    fn activations(x: &[f32]) -> Self::Activations;
    fn dot(row: &[u8], activations: &Self::Activations) -> f32;
}

fn matmul_quantized<Q: RowDot>(out: &mut [f32], x: &[f32], tokens: usize, weight: &Tensor) {
    let in_dim = weight.in_dim();
    let out_dim = weight.out_dim();
    let activations: Vec<Q::Activations> = (0..tokens)
        .map(|t| Q::activations(&x[t * in_dim..][..in_dim]))
        .collect();
    let threads = if out_dim < 32 { 1 } else { count() };
    if tokens == 0 || out_dim == 0 {
        return;
    }
    if tokens == 1 {
        for_pieces(threads, out_dim, 1, out, |_, start, _, span| {
            for (i, value) in span.iter_mut().enumerate() {
                *value = Q::dot(weight.row(start + i), &activations[0]);
            }
        });
        return;
    }

    // Tile wide projections so batched vocabulary logits never require a second full buffer.
    let tile = (65536 / tokens).clamp(1, out_dim);
    let mut rows = vec![0.0f32; tile * tokens];
    for base in (0..out_dim).step_by(tile) {
        let n = tile.min(out_dim - base);
        for_pieces(threads, n, tokens, &mut rows, |_, start, _, span| {
            for (i, outputs) in span.chunks_exact_mut(tokens).enumerate() {
                let row = weight.row(base + start + i);
                for (output, activation) in outputs.iter_mut().zip(&activations) {
                    *output = Q::dot(row, activation);
                }
            }
        });
        for (t, output) in out.chunks_exact_mut(out_dim).enumerate() {
            for (i, value) in output[base..][..n].iter_mut().enumerate() {
                *value = rows[i * tokens + t];
            }
        }
    }
}

pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    let mut sum = 0.0f32;
    for (&a, &b) in x.iter().zip(y) {
        sum += a * b;
    }
    sum
}

fn dot_f32_bytes(x: &[f32], row: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (v, b) in x.iter().zip(row.as_chunks::<4>().0) {
        sum += v * f32::from_le_bytes(*b);
    }
    sum
}

struct Q8K {
    d: Vec<f32>,
    qs: Vec<i8>,
    bsums: Vec<i32>,
}

struct Q8_0Activations {
    d: Vec<f16>,
    qs: Vec<i8>,
}

fn nearest_int(fval: f32) -> i32 {
    // llama.cpp rounds ties to even through this float addition
    let val = fval + 12582912.0;
    (val.to_bits() as i32 & 0x007f_ffff) - 0x0040_0000
}

fn quantize_q8_k(x: &[f32]) -> Q8K {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    let mut out = Q8K {
        d: vec![0.0; nb],
        qs: vec![0; x.len()],
        bsums: vec![0; nb * QK_K / 16],
    };
    for (ib, block) in x.as_chunks::<QK_K>().0.iter().enumerate() {
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in block {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let iscale = -127.0f32 / max;
        for (j, &v) in block.iter().enumerate() {
            out.qs[ib * QK_K + j] = nearest_int(iscale * v).min(127) as i8;
        }
        for j in 0..QK_K / 16 {
            out.bsums[ib * QK_K / 16 + j] = out.qs[ib * QK_K + j * 16..][..16]
                .iter()
                .map(|&q| q as i32)
                .sum();
        }
        out.d[ib] = 1.0 / iscale;
    }
    out
}

fn quantize_q8_0(x: &[f32]) -> Q8_0Activations {
    assert_eq!(x.len() % QK8_0, 0);
    let nb = x.len() / QK8_0;
    let mut out = Q8_0Activations {
        d: vec![f16::ZERO; nb],
        qs: vec![0; x.len()],
    };
    for (ib, block) in x.as_chunks::<QK8_0>().0.iter().enumerate() {
        let mut amax = 0.0f32;
        for &v in block {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.d[ib] = f16::from_f32(d);
        for (j, &v) in block.iter().enumerate() {
            out.qs[ib * QK8_0 + j] = (v * id).round() as i8;
        }
    }
    out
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

fn k_scales_and_mins(scales: &[u8; 12], bsums: &[i32]) -> i32 {
    bsums
        .iter()
        .enumerate()
        .map(|(j, &sum)| sum * scale_min_k4(scales, j / 2).1)
        .sum()
}

impl RowDot for Q8_0 {
    const BLOCK_BYTES: usize = Quant::Q8_0.block_bytes();

    type Activations = Q8_0Activations;

    fn activations(x: &[f32]) -> Self::Activations {
        quantize_q8_0(x)
    }

    fn dot(row: &[u8], y: &Self::Activations) -> f32 {
        let mut sumf = 0.0f32;
        let blocks = y.d.len();
        for ib in 0..blocks {
            let b = &row[ib * Self::BLOCK_BYTES..][..Self::BLOCK_BYTES];
            let d = f16_at(b, 0) * y.d[ib].to_f32();
            let mut sumi = 0i32;
            for j in 0..QK8_0 {
                sumi += (b[2 + j] as i8) as i32 * y.qs[ib * QK8_0 + j] as i32;
            }
            sumf += sumi as f32 * d;
        }
        sumf
    }
}

impl RowDot for Q4K {
    const BLOCK_BYTES: usize = Quant::Q4K.block_bytes();

    type Activations = Q8K;

    fn activations(x: &[f32]) -> Self::Activations {
        quantize_q8_k(x)
    }

    fn dot(row: &[u8], y: &Self::Activations) -> f32 {
        let mut sums = [0.0f32; 8];
        let mut sumf = 0.0f32;
        let blocks = y.d.len();
        for ib in 0..blocks {
            let b = &row[ib * Self::BLOCK_BYTES..][..Self::BLOCK_BYTES];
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
                        aux32[l] += scale * product;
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
}

impl RowDot for Q5K {
    const BLOCK_BYTES: usize = Quant::Q5K.block_bytes();

    type Activations = Q8K;

    fn activations(x: &[f32]) -> Self::Activations {
        quantize_q8_k(x)
    }

    fn dot(row: &[u8], y: &Self::Activations) -> f32 {
        let mut sums = [0.0f32; 8];
        let mut sumf = 0.0f32;
        let blocks = y.d.len();
        for ib in 0..blocks {
            let b = &row[ib * Self::BLOCK_BYTES..][..Self::BLOCK_BYTES];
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
                        aux32[l] += scale * product;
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
}

impl RowDot for Q6K {
    const BLOCK_BYTES: usize = Quant::Q6K.block_bytes();

    type Activations = Q8K;

    fn activations(x: &[f32]) -> Self::Activations {
        quantize_q8_k(x)
    }

    fn dot(row: &[u8], y: &Self::Activations) -> f32 {
        let mut sums = [0.0f32; 8];
        let mut sumf = 0.0f32;
        let blocks = y.d.len();
        for ib in 0..blocks {
            let b = &row[ib * Self::BLOCK_BYTES..][..Self::BLOCK_BYTES];
            let ql = &b[0..128];
            let qh = &b[128..192];
            let sc = &b[192..208];
            let yqs = &y.qs[ib * QK_K..][..QK_K];
            let d = f16_at(b, 208) * y.d[ib];

            let mut aux32 = [0i32; 8];
            for (j, &scale) in sc.iter().enumerate() {
                let g = 16 * j;
                for l in 0..16 {
                    let product = yqs[g + l] as i32 * q6_int(ql, qh, g + l);
                    aux32[l % 8] += scale as i8 as i32 * product;
                }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::scalar::fixtures::f16_bytes;
    use crate::kernels::scalar::fixtures::q4_k_block;
    use crate::kernels::scalar::fixtures::q5_k_block;
    use crate::kernels::scalar::fixtures::q6_k_block;

    #[test]
    fn quantizes_activations_per_256_values() {
        let mut x = vec![0.0f32; 256];
        x[0] = 0.5;
        x[1] = -0.25;
        x[2] = 0.25;
        x[3] = 0.1;
        let q = quantize_q8_k(&x);
        assert_eq!(&q.qs[..5], &[-127, 64, -64, -25, 0]);
        assert_eq!(q.d[0], 1.0 / -254.0);
        assert_eq!(q.bsums[0], -152);
    }

    #[test]
    fn quantizes_an_all_zero_block_to_zero() {
        let q = quantize_q8_k(&[0.0f32; 256]);
        assert_eq!(q.d[0], 0.0);
        assert!(q.qs.iter().all(|&v| v == 0));
        assert!(q.bsums.iter().all(|&v| v == 0));
    }

    #[test]
    fn rounds_half_to_even_in_q8_k() {
        let mut x = [0.0f32; 256];
        x[0] = 0.25;
        x[1] = -0.25;
        x[2] = 0.5;
        let q = quantize_q8_k(&x);
        assert_eq!(&q.qs[..3], &[-64, 64, -127]);
    }

    #[test]
    fn quantizes_activations_per_32_values_for_q8_0() {
        let mut x = vec![0.0f32; 32];
        x[0] = 1.0;
        x[1] = -0.5;
        x[2] = 0.25;
        x[3] = -1.0;
        let q = quantize_q8_0(&x);
        assert_eq!(q.d[0], f16::from_f32(1.0 / 127.0));
        assert_eq!(&q.qs[..4], &[127, -64, 32, -127]);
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
        let got = Q4K::dot(&bytes, &q);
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
        let got = Q5K::dot(&bytes, &q);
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
        let got = Q6K::dot(&bytes, &q);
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
        let got = Q8_0::dot(&bytes, &q);
        assert!((got as f64 - want).abs() < 1e-3, "got {got}, want {want}");
    }

    #[test]
    fn multiplies_every_token_by_the_same_rows() {
        let rows: [[f32; 4]; 2] = [[1.0, -2.0, 3.0, 0.5], [0.0, 1.0, 1.0, -1.0]];
        let bytes: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let weight = Tensor::from_parts(Quant::F32, 4, 2, bytes.to_vec());
        let x: Vec<f32> = (0..12).map(|i| i as f32 * 0.25).collect();
        let mut out = vec![0.0; 6];
        matmul(&mut out, &x, 3, &weight);
        for t in 0..3 {
            let mut one = vec![0.0; 2];
            matmul(&mut one, &x[t * 4..][..4], 1, &weight);
            assert_eq!(one, out[t * 2..][..2], "token {t}");
        }
        assert_eq!(out[0], 0.25 * -2.0 + 0.5 * 3.0 + 0.75 * 0.5);
    }
}
