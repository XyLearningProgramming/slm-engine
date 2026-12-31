use crate::kernels::for_pieces;
use crate::kernels::formats::Q4K;
use crate::kernels::formats::Q5K;
use crate::kernels::formats::Q6K;
use crate::kernels::formats::Q8_0;
use crate::kernels::isa::isa;
use crate::kernels::pieces;

use crate::kernels::isa::Isa;
use crate::weights::Quant;
use crate::weights::Tensor;
use half::f16;

pub(super) const QK_K: usize = 256;
pub(super) const QK8_0: usize = 32;

/// The fewest rows a piece holds: a row costs a few hundred nanoseconds, so a smaller piece
/// would spend more on being claimed than on being worked.
const MINIMUM_ROWS: usize = 32;

pub(super) fn matmul(out: &mut [f32], x: &[f32], tokens: usize, weight: &Tensor) {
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
                    out[t * out_dim + o] =
                        super::scalar::dot_f32_bytes(&x[t * in_dim..][..in_dim], row);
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
    type Activations: Sync + Q8Values;

    fn activations(x: &[f32]) -> Self::Activations;
    fn dot(row: &[u8], activations: &Self::Activations) -> f32;
    fn dots(row: &[u8], activations: &[Self::Activations], packed: &[i8], out: &mut [f32]);
}

fn matmul_quantized<Q: RowDot>(out: &mut [f32], x: &[f32], tokens: usize, weight: &Tensor) {
    let in_dim = weight.in_dim();
    let out_dim = weight.out_dim();
    let activations: Vec<Q::Activations> = (0..tokens)
        .map(|t| Q::activations(&x[t * in_dim..][..in_dim]))
        .collect();
    if tokens == 0 || out_dim == 0 {
        return;
    }
    if tokens == 1 {
        for_pieces(
            pieces(out_dim, MINIMUM_ROWS),
            out_dim,
            1,
            out,
            |_, start, _, span| {
                for (i, value) in span.iter_mut().enumerate() {
                    *value = Q::dot(weight.row(start + i), &activations[0]);
                }
            },
        );
        return;
    }

    // The pair kernels serve the tokens in blocks, so the interleaved pair buffer stays
    // `BLOCK` tokens wide instead of the whole step's: a full step's buffer (1.7 MB at 416
    // tokens) measurably slowed the delta net after each matmul, and at `BLOCK` tokens the
    // buffer sits in the caches beside the weight tile. The scalar variant unpacks a row
    // once for the whole step, so it serves all tokens in one block; a block of fewer than
    // `MIN_PAIR_TOKENS` tokens runs the per-token dots through the kernel's own threshold.
    let blocked = matches!(isa(), Isa::Avx2) && tokens >= MIN_PAIR_TOKENS;
    let mut packed = vec![0i8; if blocked { BLOCK * in_dim } else { 0 }];

    // Tile wide projections so batched vocabulary logits never require a second full buffer.
    // A tiled row costs `tokens` dots, so the minimum of rows shrinks by that factor: the
    // piece keeps the same work, not the same row count.
    let tile = (65536 / tokens).clamp(1, out_dim);
    let minimum = MINIMUM_ROWS.div_ceil(tokens);
    let mut rows = vec![0.0f32; tile * tokens];
    let mut b = 0;
    while b < tokens {
        let block = if blocked {
            BLOCK.min(tokens - b)
        } else {
            tokens
        };
        if blocked && block >= MIN_PAIR_TOKENS {
            interleave_into(&mut packed, &activations[b..b + block]);
        }
        for base in (0..out_dim).step_by(tile) {
            let n = tile.min(out_dim - base);
            for_pieces(
                pieces(n, minimum),
                n,
                tokens,
                &mut rows,
                |_, start, _, span| {
                    for (i, outputs) in span.chunks_exact_mut(tokens).enumerate() {
                        Q::dots(
                            weight.row(base + start + i),
                            &activations[b..b + block],
                            &packed,
                            &mut outputs[b..b + block],
                        );
                    }
                },
            );
            for t in b..b + block {
                let output = &mut out[t * out_dim..][..out_dim];
                for (i, value) in output[base..][..n].iter_mut().enumerate() {
                    *value = rows[i * tokens + t];
                }
            }
        }
        b += block;
    }
}

pub(super) struct Q8K {
    pub(super) d: Vec<f32>,
    pub(super) qs: Vec<i8>,
    pub(super) bsums: Vec<i16>,
}

pub(super) struct Q8_0Activations {
    pub(super) d: Vec<f16>,
    pub(super) qs: Vec<i8>,
}

/// The fewest tokens at which the AVX2 pair path serves a step (measured: parity at two and
/// three, a win from four).
pub(super) const MIN_PAIR_TOKENS: usize = 4;

/// The tokens the pair kernels of one matmul call serve in one pass: the interleaved pair
/// buffer holds this many tokens' values (64 KiB at an input width of 1024) instead of the
/// whole step's, whose 1.7 MiB at 416 tokens measurably slowed the delta net that follows
/// each matmul. Measured on the 416-token prompt step in the x86_64 container at 2 CPUs,
/// against 32, 128 and 256: 64 gave the least matmul and delta_net time (32 within two per
/// cent, 256 the most, and the delta net's slowdown returns as the buffer grows).
const BLOCK: usize = 64;

/// The quantized values of a token's activations, the only part the pair kernels read through
/// the interleaved layout.
pub(super) trait Q8Values {
    fn qs(&self) -> &[i8];
}

impl Q8Values for Q8K {
    fn qs(&self) -> &[i8] {
        &self.qs
    }
}

impl Q8Values for Q8_0Activations {
    fn qs(&self) -> &[i8] {
        &self.qs
    }
}

/// Interleaves the quantized activations of each token pair into `packed`: for pair
/// `(t, t + 1)` and every 16-value group, token `t`'s 16 values then token `t + 1`'s, so a
/// weight chunk's two halves for the pair are two contiguous vector loads. The buffer must
/// hold two values' bytes per pair.
pub(super) fn interleave_into<A: Q8Values>(packed: &mut [i8], ys: &[A]) {
    let values = ys.first().map_or(0, |y| y.qs().len());
    let pairs = ys.len() / 2;
    assert!(packed.len() >= pairs * 2 * values);
    for p in 0..pairs {
        let (a, b) = (ys[2 * p].qs(), ys[2 * p + 1].qs());
        for g in 0..values / 16 {
            let dst = p * 2 * values + g * 32;
            packed[dst..dst + 16].copy_from_slice(&a[g * 16..g * 16 + 16]);
            packed[dst + 16..dst + 32].copy_from_slice(&b[g * 16..g * 16 + 16]);
        }
    }
}

/// The interleaved pairs for the AVX2 multi-token path, empty everywhere else: the scalar
/// variant and the single-token dots read the per-token layout, and `isa()` reports `Avx2`
/// only where the pair kernels run.
/// The interleaved pairs as one owned buffer, for the AVX2 tests.
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn pack_pairs<A: Q8Values>(ys: &[A]) -> Vec<i8> {
    if ys.len() < MIN_PAIR_TOKENS || !matches!(isa(), Isa::Avx2) {
        return Vec::new();
    }
    let values = ys.first().map_or(0, |y| y.qs().len());
    let mut packed = vec![0i8; (ys.len() / 2) * 2 * values];
    interleave_into(&mut packed, ys);
    packed
}

fn nearest_int(fval: f32) -> i32 {
    // llama.cpp rounds ties to even through this float addition
    let val = fval + 12582912.0;
    (val.to_bits() as i32 & 0x007f_ffff) - 0x0040_0000
}

pub(super) fn quantize_q8_k(x: &[f32]) -> Q8K {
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
                .sum::<i32>() as i16;
        }
        out.d[ib] = 1.0 / iscale;
    }
    out
}

pub(super) fn quantize_q8_0(x: &[f32]) -> Q8_0Activations {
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

impl RowDot for Q8_0 {
    type Activations = Q8_0Activations;

    fn activations(x: &[f32]) -> Self::Activations {
        quantize_q8_0(x)
    }

    fn dot(row: &[u8], y: &Self::Activations) -> f32 {
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::q8_0(row, y) }
            }
            _ => super::scalar::q8_0(row, y),
        }
    }

    fn dots(row: &[u8], ys: &[Self::Activations], packed: &[i8], out: &mut [f32]) {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = packed;
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::q8_0_dots(row, ys, packed, out) }
            }
            _ => super::scalar::q8_0_dots(row, ys, out),
        }
    }
}

impl RowDot for Q4K {
    type Activations = Q8K;

    fn activations(x: &[f32]) -> Self::Activations {
        quantize_q8_k(x)
    }

    fn dot(row: &[u8], y: &Self::Activations) -> f32 {
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::q4_k(row, y) }
            }
            _ => super::scalar::q4_k(row, y),
        }
    }

    fn dots(row: &[u8], ys: &[Self::Activations], packed: &[i8], out: &mut [f32]) {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = packed;
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::q4_k_dots(row, ys, packed, out) }
            }
            _ => super::scalar::q4_k_dots(row, ys, out),
        }
    }
}

impl RowDot for Q5K {
    type Activations = Q8K;

    fn activations(x: &[f32]) -> Self::Activations {
        quantize_q8_k(x)
    }

    fn dot(row: &[u8], y: &Self::Activations) -> f32 {
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::q5_k(row, y) }
            }
            _ => super::scalar::q5_k(row, y),
        }
    }

    fn dots(row: &[u8], ys: &[Self::Activations], packed: &[i8], out: &mut [f32]) {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = packed;
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::q5_k_dots(row, ys, packed, out) }
            }
            _ => super::scalar::q5_k_dots(row, ys, out),
        }
    }
}

impl RowDot for Q6K {
    type Activations = Q8K;

    fn activations(x: &[f32]) -> Self::Activations {
        quantize_q8_k(x)
    }

    fn dot(row: &[u8], y: &Self::Activations) -> f32 {
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::q6_k(row, y) }
            }
            _ => super::scalar::q6_k(row, y),
        }
    }

    fn dots(row: &[u8], ys: &[Self::Activations], packed: &[i8], out: &mut [f32]) {
        #[cfg(not(target_arch = "x86_64"))]
        let _ = packed;
        match isa() {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                // SAFETY: `isa()` returns `Avx2` only when the CPU reports avx2, fma and f16c.
                unsafe { super::avx2::q6_k_dots(row, ys, packed, out) }
            }
            _ => super::scalar::q6_k_dots(row, ys, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interleaved_pairs_hold_each_two_tokens_values() {
        let mut ys: Vec<Q8K> = (0..5)
            .map(|t| {
                let x: Vec<f32> = (0..4 * QK_K)
                    .map(|v| (t * 7 + v % 13) as f32 * 0.25 - 2.0)
                    .collect();
                quantize_q8_k(&x)
            })
            .collect();
        ys.truncate(4);
        let mut packed = vec![0i8; 2 * 2 * 4 * QK_K];
        interleave_into(&mut packed, &ys);
        for p in 0..2 {
            for g in 0..4 * QK_K / 16 {
                let dst = p * 2 * 4 * QK_K + g * 32;
                for v in 0..16 {
                    let expected = ys[2 * p].qs[g * 16 + v];
                    assert_eq!(packed[dst + v], expected, "pair {p} group {g} value {v}");
                }
                for v in 0..16 {
                    let expected = ys[2 * p + 1].qs[g * 16 + v];
                    assert_eq!(
                        packed[dst + 16 + v],
                        expected,
                        "pair {p} group {g} second value {v}"
                    );
                }
            }
        }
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
