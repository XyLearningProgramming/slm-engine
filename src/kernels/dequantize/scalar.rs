use crate::kernels::formats::Q4K;
use crate::kernels::formats::Q5K;
use crate::kernels::formats::Q6K;
use crate::kernels::formats::Q8_0;
use crate::kernels::formats::f16_at;
use crate::kernels::formats::q6_int;
use crate::kernels::formats::scale_min_k4;
use crate::weights::Quant;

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

trait Dequantize {
    const BLOCK_VALUES: usize;
    const BLOCK_BYTES: usize;

    fn dequantize_block(bytes: &[u8], out: &mut [f32]);
}

fn dequantize_blocks<Q: Dequantize>(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % Q::BLOCK_VALUES, 0);
    assert_eq!(bytes.len(), out.len() / Q::BLOCK_VALUES * Q::BLOCK_BYTES);
    for ib in 0..out.len() / Q::BLOCK_VALUES {
        let b = &bytes[ib * Q::BLOCK_BYTES..][..Q::BLOCK_BYTES];
        let block = &mut out[ib * Q::BLOCK_VALUES..][..Q::BLOCK_VALUES];
        Q::dequantize_block(b, block);
    }
}

impl Dequantize for Q8_0 {
    const BLOCK_VALUES: usize = Quant::Q8_0.block_values();
    const BLOCK_BYTES: usize = Quant::Q8_0.block_bytes();

    fn dequantize_block(b: &[u8], block: &mut [f32]) {
        let d = f16_at(b, 0);
        for (o, &q) in block.iter_mut().zip(&b[2..]) {
            *o = d * q as i8 as f32;
        }
    }
}

impl Dequantize for Q4K {
    const BLOCK_VALUES: usize = Quant::Q4K.block_values();
    const BLOCK_BYTES: usize = Quant::Q4K.block_bytes();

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

impl Dequantize for Q5K {
    const BLOCK_VALUES: usize = Quant::Q5K.block_values();
    const BLOCK_BYTES: usize = Quant::Q5K.block_bytes();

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

impl Dequantize for Q6K {
    const BLOCK_VALUES: usize = Quant::Q6K.block_values();
    const BLOCK_BYTES: usize = Quant::Q6K.block_bytes();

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::fixtures::f16_bytes;
    use crate::kernels::fixtures::q4_k_block;
    use crate::kernels::fixtures::q5_k_block;
    use crate::kernels::fixtures::q6_k_block;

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
    fn dequantizes_q5_k() {
        let (bytes, expected) = q5_k_block();
        let mut out = vec![0.0f32; 256];
        dequantize(&bytes, Quant::Q5K, &mut out);
        for (o, &e) in out.iter().zip(&expected) {
            assert!((o - e).abs() < 1e-5, "{o} vs {e}");
        }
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
}
