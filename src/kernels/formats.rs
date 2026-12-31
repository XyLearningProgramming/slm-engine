use half::f16;

pub(super) struct Q8_0;

pub(super) struct Q4K;

pub(super) struct Q5K;

pub(super) struct Q6K;

pub(super) fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[i], b[i + 1]])).to_f32()
}

pub(super) fn scale_min_k4(scales: &[u8; 12], j: usize) -> (i32, i32) {
    if j < 4 {
        ((scales[j] & 63) as i32, (scales[j + 4] & 63) as i32)
    } else {
        let s = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (s as i32, m as i32)
    }
}

pub(super) fn q6_int(ql: &[u8], qh: &[u8], v: usize) -> i32 {
    let half = v / 128;
    let w = v % 128;
    let l = w % 32;
    let grp = w / 32;
    let byte = ql[64 * half + l + if grp % 2 == 1 { 32 } else { 0 }];
    let nib = if grp < 2 { byte & 0xF } else { byte >> 4 };
    let bits = (qh[32 * half + l] >> (2 * grp)) & 3;
    ((nib | (bits << 4)) as i32) - 32
}
