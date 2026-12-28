use crate::weights::{Quant, Tensor};
use half::f16;

const QK_K: usize = 256;
const QK8_0: usize = 32;

pub fn matmul(out: &mut [f32], x: &[f32], weight: Tensor) {
    assert_eq!(
        x.len(),
        weight.in_dim(),
        "the activation and the weight rows have different lengths"
    );
    assert_eq!(
        out.len(),
        weight.out_dim(),
        "the output and the weight row count differ"
    );
    match weight.format() {
        Quant::F32 => {
            for (o, row) in out.iter_mut().zip(weight.rows()) {
                *o = dot_f32_bytes(x, row);
            }
        }
        Quant::Q8_0 => matmul_quantized::<Q8_0>(out, x, weight),
        Quant::Q4K => matmul_quantized::<Q4K>(out, x, weight),
        Quant::Q5K => matmul_quantized::<Q5K>(out, x, weight),
        Quant::Q6K => matmul_quantized::<Q6K>(out, x, weight),
    }
}

trait Quantized {
    const BLOCK_VALUES: usize;
    const BLOCK_BYTES: usize;
    type Activations;

    fn activations(x: &[f32]) -> Self::Activations;
    fn dot(row: &[u8], activations: &Self::Activations) -> f32;
    fn dequantize_block(bytes: &[u8], out: &mut [f32]);
}

struct Q8_0;

struct Q4K;

struct Q5K;

struct Q6K;

fn matmul_quantized<Q: Quantized>(out: &mut [f32], x: &[f32], weight: Tensor) {
    let activations = Q::activations(x);
    for (o, row) in out.iter_mut().zip(weight.rows()) {
        *o = Q::dot(row, &activations);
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

fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[i], b[i + 1]])).to_f32()
}

fn scale_min_k4(scales: &[u8; 12], j: usize) -> (i32, i32) {
    if j < 4 {
        ((scales[j] & 63) as i32, (scales[j + 4] & 63) as i32)
    } else {
        let s = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (s as i32, m as i32)
    }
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

fn q6_int(ql: &[u8], qh: &[u8], v: usize) -> i32 {
    let half = v / 128;
    let w = v % 128;
    let l = w % 32;
    let grp = w / 32;
    let byte = ql[64 * half + l + if grp % 2 == 1 { 32 } else { 0 }];
    let nib = if grp < 2 { byte & 0xF } else { byte >> 4 };
    let bits = (qh[32 * half + l] >> (2 * grp)) & 3;
    ((nib | (bits << 4)) as i32) - 32
}

fn k_scales_and_mins(scales: &[u8; 12], bsums: &[i32]) -> i32 {
    bsums
        .iter()
        .enumerate()
        .map(|(j, &sum)| sum * scale_min_k4(scales, j / 2).1)
        .sum()
}

impl Quantized for Q8_0 {
    const BLOCK_VALUES: usize = Quant::Q8_0.block_values();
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

    fn dequantize_block(b: &[u8], block: &mut [f32]) {
        let d = f16_at(b, 0);
        for (o, &q) in block.iter_mut().zip(&b[2..]) {
            *o = d * q as i8 as f32;
        }
    }
}

impl Quantized for Q4K {
    const BLOCK_VALUES: usize = Quant::Q4K.block_values();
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

    fn dequantize_block(b: &[u8], block: &mut [f32]) {
        let d = f16_at(b, 0);
        let dmin = f16_at(b, 2);
        let scales: &[u8; 12] = b[4..16].try_into().unwrap();
        let qs = &b[16..];
        for (p, pair) in block.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let (s1, m1) = scale_min_k4(scales, 2 * p);
            let (s2, m2) = scale_min_k4(scales, 2 * p + 1);
            let (d1, d2) = (d * s1 as f32, d * s2 as f32);
            let (min1, min2) = (dmin * m1 as f32, dmin * m2 as f32);
            for l in 0..32 {
                pair[l] = d1 * (qs[32 * p + l] & 0xF) as f32 - min1;
                pair[32 + l] = d2 * (qs[32 * p + l] >> 4) as f32 - min2;
            }
        }
    }
}

impl Quantized for Q5K {
    const BLOCK_VALUES: usize = Quant::Q5K.block_values();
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

    fn dequantize_block(b: &[u8], block: &mut [f32]) {
        let d = f16_at(b, 0);
        let dmin = f16_at(b, 2);
        let scales: &[u8; 12] = b[4..16].try_into().unwrap();
        let qh = &b[16..48];
        let qs = &b[48..];
        for (p, pair) in block.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let (s1, m1) = scale_min_k4(scales, 2 * p);
            let (s2, m2) = scale_min_k4(scales, 2 * p + 1);
            let (d1, d2) = (d * s1 as f32, d * s2 as f32);
            let (min1, min2) = (dmin * m1 as f32, dmin * m2 as f32);
            let (u1, u2) = (1 << (2 * p), 2 << (2 * p));
            for l in 0..32 {
                pair[l] = d1
                    * ((qs[32 * p + l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32
                    - min1;
                pair[32 + l] = d2
                    * ((qs[32 * p + l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32
                    - min2;
            }
        }
    }
}

impl Quantized for Q6K {
    const BLOCK_VALUES: usize = Quant::Q6K.block_values();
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

    fn dequantize_block(b: &[u8], block: &mut [f32]) {
        let d = f16_at(b, 208);
        for (half, chunk) in block.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let ql = &b[0..128];
            let qh = &b[128..192];
            let sc = &b[192..208];
            for l in 0..32 {
                let is = l / 16;
                chunk[l] =
                    d * sc[8 * half + is] as i8 as f32 * q6_int(ql, qh, half * 128 + l) as f32;
                chunk[32 + l] = d
                    * sc[8 * half + is + 2] as i8 as f32
                    * q6_int(ql, qh, half * 128 + l + 32) as f32;
                chunk[64 + l] = d
                    * sc[8 * half + is + 4] as i8 as f32
                    * q6_int(ql, qh, half * 128 + l + 64) as f32;
                chunk[96 + l] = d
                    * sc[8 * half + is + 6] as i8 as f32
                    * q6_int(ql, qh, half * 128 + l + 96) as f32;
            }
        }
    }
}

pub fn dequantize(bytes: &[u8], format: Quant, out: &mut [f32]) {
    match format {
        Quant::F32 => {
            assert_eq!(bytes.len(), out.len() * 4);
            for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*b);
            }
        }
        Quant::Q8_0 => dequantize_blocks::<Q8_0>(bytes, out),
        Quant::Q4K => dequantize_blocks::<Q4K>(bytes, out),
        Quant::Q5K => dequantize_blocks::<Q5K>(bytes, out),
        Quant::Q6K => dequantize_blocks::<Q6K>(bytes, out),
    }
}

fn dequantize_blocks<Q: Quantized>(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % Q::BLOCK_VALUES, 0);
    assert_eq!(bytes.len(), out.len() / Q::BLOCK_VALUES * Q::BLOCK_BYTES);
    for ib in 0..out.len() / Q::BLOCK_VALUES {
        let b = &bytes[ib * Q::BLOCK_BYTES..][..Q::BLOCK_BYTES];
        let block = &mut out[ib * Q::BLOCK_VALUES..][..Q::BLOCK_VALUES];
        Q::dequantize_block(b, block);
    }
}

pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    assert_eq!(x.len(), weight.len());
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += f64::from(v) * f64::from(v);
    }
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    for (v, w) in x.iter_mut().zip(weight) {
        *v = *v * scale * w;
    }
}

pub fn l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += f64::from(v) * f64::from(v);
    }
    let mean = (sum / n as f64) as f32;
    let scale = 1.0f32 / (mean + eps / n as f32).sqrt();
    let inv = 1.0f32 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v = *v * scale * inv;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bytes(x: f32) -> [u8; 2] {
        f16::from_f32(x).to_le_bytes()
    }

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
    fn dequantizes_q8_0() {
        let qs: [i8; 32] = core::array::from_fn(|i| (i as i8) - 16);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16_bytes(2.0));
        for &v in &qs {
            bytes.push(v as u8);
        }
        let mut out = vec![0.0f32; 32];
        dequantize(&bytes, Quant::Q8_0, &mut out);
        for (o, &v) in out.iter().zip(&qs) {
            assert_eq!(*o, 2.0 * v as f32);
        }
    }

    fn q4_k_block() -> (Vec<u8>, Vec<f32>) {
        let scales: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let qs: Vec<u8> = (0..128).map(|i| (i * 7 + 3) as u8).collect();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16_bytes(2.0));
        bytes.extend_from_slice(&f16_bytes(0.25));
        bytes.extend_from_slice(&scales);
        bytes.extend_from_slice(&qs);

        let (d, dmin) = (2.0f32, 0.25f32);
        let mut expected = vec![0.0f32; 256];
        for j in 0..8 {
            let (s, m) = if j < 4 {
                (scales[j] & 63, scales[j + 4] & 63)
            } else {
                (
                    (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
                    (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                )
            };
            for l in 0..32 {
                let byte = qs[32 * (j / 2) + l];
                let nib = if j % 2 == 0 { byte & 0xF } else { byte >> 4 };
                expected[32 * j + l] = d * s as f32 * nib as f32 - dmin * m as f32;
            }
        }
        (bytes, expected)
    }

    #[test]
    fn dequantizes_q4_k() {
        let (bytes, expected) = q4_k_block();
        let mut out = vec![0.0f32; 256];
        dequantize(&bytes, Quant::Q4K, &mut out);
        for (o, &e) in out.iter().zip(&expected) {
            assert!((o - e).abs() < 1e-5, "{o} vs {e}");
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
        let got = Q4K::dot(&bytes, &q);
        assert!(
            (got as f64 - want).abs() < 1e-3 + 1e-5 * want.abs(),
            "got {got}, want {want}"
        );
    }

    fn q5_k_block() -> (Vec<u8>, Vec<f32>) {
        let scales: [u8; 12] = [2, 3, 1, 4, 6, 5, 8, 7, 10, 9, 12, 11];
        let qh: Vec<u8> = (0..32).map(|i| (i * 11 + 5) as u8).collect();
        let qs: Vec<u8> = (0..128).map(|i| (i * 5 + 9) as u8).collect();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16_bytes(1.5));
        bytes.extend_from_slice(&f16_bytes(0.5));
        bytes.extend_from_slice(&scales);
        bytes.extend_from_slice(&qh);
        bytes.extend_from_slice(&qs);

        let (d, dmin) = (1.5f32, 0.5f32);
        let mut expected = vec![0.0f32; 256];
        for p in 0..4 {
            let (s1, m1) = scale_min_k4(&scales, 2 * p);
            let (s2, m2) = scale_min_k4(&scales, 2 * p + 1);
            for l in 0..32 {
                let hi1 = if qh[l] & (1 << (2 * p)) != 0 {
                    16.0
                } else {
                    0.0
                };
                let hi2 = if qh[l] & (2 << (2 * p)) != 0 {
                    16.0
                } else {
                    0.0
                };
                expected[64 * p + l] =
                    d * s1 as f32 * ((qs[32 * p + l] & 0xF) as f32 + hi1) - dmin * m1 as f32;
                expected[64 * p + 32 + l] =
                    d * s2 as f32 * ((qs[32 * p + l] >> 4) as f32 + hi2) - dmin * m2 as f32;
            }
        }
        (bytes, expected)
    }

    #[test]
    fn dequantizes_q5_k() {
        let (bytes, expected) = q5_k_block();
        let mut out = vec![0.0f32; 256];
        dequantize(&bytes, Quant::Q5K, &mut out);
        for (o, &e) in out.iter().zip(&expected) {
            assert!((o - e).abs() < 1e-5, "{o} vs {e}");
        }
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

    fn q6_k_block() -> (Vec<u8>, Vec<f32>) {
        let ql: Vec<u8> = (0..128).map(|i| (i * 3 + 1) as u8).collect();
        let qh: Vec<u8> = (0..64).map(|i| (i * 7 + 2) as u8).collect();
        let sc: Vec<i8> = (1..=16).map(|i| (i as i8) - 8).collect();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&ql);
        bytes.extend_from_slice(&qh);
        for &v in &sc {
            bytes.push(v as u8);
        }
        bytes.extend_from_slice(&f16_bytes(2.0));

        let d = 2.0f32;
        let mut expected = vec![0.0f32; 256];
        for half in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q = |grp: usize, byte: u8| {
                    let bits = (qh[32 * half + l] >> (2 * grp)) & 3;
                    ((byte | (bits << 4)) as i32 - 32) as f32
                };
                expected[128 * half + l] =
                    d * sc[8 * half + is] as f32 * q(0, ql[64 * half + l] & 0xF);
                expected[128 * half + 32 + l] =
                    d * sc[8 * half + is + 2] as f32 * q(1, ql[64 * half + 32 + l] & 0xF);
                expected[128 * half + 64 + l] =
                    d * sc[8 * half + is + 4] as f32 * q(2, ql[64 * half + l] >> 4);
                expected[128 * half + 96 + l] =
                    d * sc[8 * half + is + 6] as f32 * q(3, ql[64 * half + 32 + l] >> 4);
            }
        }
        (bytes, expected)
    }

    #[test]
    fn dequantizes_q6_k() {
        let (bytes, expected) = q6_k_block();
        let mut out = vec![0.0f32; 256];
        dequantize(&bytes, Quant::Q6K, &mut out);
        for (o, &e) in out.iter().zip(&expected) {
            assert!((o - e).abs() < 1e-5, "{o} vs {e}");
        }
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
    fn rms_norms_a_fixed_input() {
        let mut x = [1.0, 2.0, 3.0, 4.0];
        let weight = [0.5, 1.0, 1.5, 2.0];
        rms_norm(&mut x, &weight, 1e-6);
        let expected = [0.18257418, 0.73029673, 1.6431677, 2.921187];
        for (got, &want) in x.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn l2_norms_a_fixed_input() {
        let mut x = [3.0, 4.0];
        l2_norm(&mut x, 1e-6);
        let expected = [0.59999996, 0.79999995];
        for (got, &want) in x.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn evaluates_the_activation_functions() {
        assert!((silu(1.0) - 0.7310586).abs() < 1e-6);
        assert_eq!(silu(0.0), 0.0);
        assert_eq!(sigmoid(0.0), 0.5);
        assert!((sigmoid(2.0) - 0.880797).abs() < 1e-6);
        assert_eq!(softplus(21.0), 21.0);
        assert!((softplus(0.5) - 0.974077).abs() < 1e-6);
        assert!((softplus(-1.0) - 0.31326166).abs() < 1e-6);
    }
}
