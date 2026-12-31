use crate::kernels::formats::scale_min_k4;
use half::f16;

pub(super) fn f16_bytes(x: f32) -> [u8; 2] {
    f16::from_f32(x).to_le_bytes()
}

pub(super) fn q4_k_block() -> (Vec<u8>, Vec<f32>) {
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

pub(super) fn q5_k_block() -> (Vec<u8>, Vec<f32>) {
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

pub(super) fn q6_k_block() -> (Vec<u8>, Vec<f32>) {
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
            expected[128 * half + l] = d * sc[8 * half + is] as f32 * q(0, ql[64 * half + l] & 0xF);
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
