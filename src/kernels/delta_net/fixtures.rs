use super::state::DeltaNetLayer;
use super::state::StepPages;

/// One variant's entry, as the helpers pass it around.
pub(super) type Kernel =
    unsafe fn(&[f32], &[f32], &[f32], &mut [f32], DeltaNetLayer<'_>, &[u32], StepPages<'_>);

/// A scenario's layer shape, and how the pool splits a state page into pieces.
pub(super) struct Shape {
    pub heads: usize,
    pub k_heads: usize,
    pub head_dim: usize,
    pub kernel: usize,
    pub pieces: Vec<usize>,
}

/// The small scenarios' shape: a matrix row and the convolution history both cross a piece
/// boundary.
pub(super) fn small() -> Shape {
    Shape {
        heads: 2,
        k_heads: 2,
        head_dim: 8,
        kernel: 4,
        pieces: vec![100, 100, 72],
    }
}

/// The real model's shape: 16 value heads and 16 key heads, head dimension 128, convolution
/// kernel 4, so the mixed convolution row is 6,144 wide; page pieces of about 49,000 floats,
/// so rows cross piece boundaries.
pub(super) fn real() -> Shape {
    Shape {
        heads: 16,
        k_heads: 16,
        head_dim: 128,
        kernel: 4,
        pieces: vec![49000, 49000, 49000, 49000, 49000, 35576],
    }
}

pub(super) const EPS: f32 = 1e-6;

impl Shape {
    pub fn width(&self) -> usize {
        (2 * self.k_heads + self.heads) * self.head_dim
    }

    pub fn value_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn state_floats(&self) -> usize {
        self.heads * self.head_dim * self.head_dim + (self.kernel - 1) * self.width()
    }
}

/// Pseudo-random floats in [-1, 1), the same values on every run.
pub(super) fn random_vec(seed: &mut u64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 33) as f32) / (1u64 << 31) as f32 - 1.0
        })
        .collect()
}

pub(super) fn weights(shape: &Shape, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut seed = seed;
    (
        random_vec(&mut seed, shape.heads),
        random_vec(&mut seed, shape.heads),
        random_vec(&mut seed, shape.width() * shape.kernel),
    )
}

pub(super) fn rows(shape: &Shape, seed: &mut u64, tokens: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (
        random_vec(seed, tokens * shape.width()),
        random_vec(seed, tokens * shape.heads),
        random_vec(seed, tokens * shape.heads),
    )
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// The plainly written per-token reference: the short causal convolution over the history
/// rows and the token's row, the L2-normalized q and k heads, the recurrent state decayed
/// by the token's gate with the token written into it, and the output read from the state.
/// The state is one head_dim by head_dim matrix per head, row j a value row and column i a
/// key column; the history holds the kernel-1 rows before the token, oldest first.
#[allow(clippy::too_many_arguments)]
fn reference_token(
    shape: &Shape,
    state: &mut [f64],
    history: &mut [f64],
    qkv: &[f32],
    b: &[f32],
    a: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    conv_weight: &[f32],
    out: &mut [f32],
) {
    let hd = shape.head_dim;
    let key_dim = shape.k_heads * hd;
    let width = shape.width();
    let kernel = shape.kernel;
    let mut conv = vec![0.0f64; width];
    for c in 0..width {
        let mut acc = 0.0f64;
        for j in 0..kernel {
            let input = if j + 1 == kernel {
                f64::from(qkv[c])
            } else {
                history[j * width + c]
            };
            acc += f64::from(conv_weight[c * kernel + j]) * input;
        }
        conv[c] = acc / (1.0 + (-acc).exp());
    }
    let norm = |conv: &mut [f64], at: usize| {
        let sum: f64 = (0..hd).map(|i| conv[at + i] * conv[at + i]).sum();
        let scale = 1.0 / (sum + f64::from(EPS)).sqrt();
        for i in 0..hd {
            conv[at + i] *= scale;
        }
    };
    for h in 0..shape.k_heads {
        norm(&mut conv, h * hd);
        norm(&mut conv, key_dim + h * hd);
    }
    for h in 0..shape.heads {
        let beta = 1.0 / (1.0 + (-f64::from(b[h])).exp());
        let decay = (f64::from(ssm_a[h]) * softplus(f64::from(a[h] + dt_bias[h]))).exp();
        let offset = h * hd * hd;
        let k = |i: usize| conv[key_dim + h * hd + i];
        let v = |j: usize| conv[2 * key_dim + h * hd + j];
        for j in 0..hd {
            for i in 0..hd {
                state[offset + j * hd + i] *= decay;
            }
            let sum: f64 = (0..hd).map(|i| state[offset + j * hd + i] * k(i)).sum();
            let d = (v(j) - sum) * beta;
            for i in 0..hd {
                state[offset + j * hd + i] += k(i) * d;
            }
        }
        for j in 0..hd {
            let sum: f64 = (0..hd)
                .map(|i| state[offset + j * hd + i] * conv[h * hd + i])
                .sum();
            out[h * hd + j] = (sum / (hd as f64).sqrt()) as f32;
        }
    }
    history.copy_within(width.., 0);
    for c in 0..width {
        history[(kernel - 2) * width + c] = f64::from(qkv[c]);
    }
}

/// The reference's answer for one sequence: its output rows and the page it leaves behind.
#[allow(clippy::too_many_arguments)]
pub(super) fn reference(
    shape: &Shape,
    read: &[f32],
    qkv: &[f32],
    b: &[f32],
    a: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    conv_weight: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let tokens = qkv.len() / shape.width();
    let mut page: Vec<f64> = read.iter().map(|v| f64::from(*v)).collect();
    let mut out = vec![0.0f32; tokens * shape.value_dim()];
    for t in 0..tokens {
        let (state, history) = page.split_at_mut(shape.heads * shape.head_dim * shape.head_dim);
        reference_token(
            shape,
            state,
            history,
            &qkv[t * shape.width()..][..shape.width()],
            &b[t * shape.heads..][..shape.heads],
            &a[t * shape.heads..][..shape.heads],
            dt_bias,
            ssm_a,
            conv_weight,
            &mut out[t * shape.value_dim()..][..shape.value_dim()],
        );
    }
    (out, page.into_iter().map(|v| v as f32).collect())
}

/// The pieces of a page the way `shape` splits it, to read.
pub(super) fn split_read<'a>(shape: &Shape, page: &'a [f32]) -> Vec<&'a [f32]> {
    let mut pieces = Vec::with_capacity(shape.pieces.len());
    let mut at = 0;
    for &len in &shape.pieces {
        pieces.push(&page[at..at + len]);
        at += len;
    }
    pieces
}

/// The pieces of a page the way `shape` splits it, to write.
pub(super) fn split_write<'a>(shape: &Shape, page: &'a mut [f32]) -> Vec<&'a mut [f32]> {
    let mut pieces = Vec::with_capacity(shape.pieces.len());
    let mut tail = page;
    for &len in &shape.pieces {
        let (piece, rest) = tail.split_at_mut(len);
        pieces.push(piece);
        tail = rest;
    }
    pieces
}

/// One sequence as `run` takes it: its read page and its token rows.
pub(super) type Sequence<'a> = (&'a [f32], &'a [f32], &'a [f32], &'a [f32]);

/// Calls `kernel` over the given sequences, each reading its own page and writing a fresh
/// one split the way `shape` splits it, and returns the output rows of all sequences in
/// order and the pages written.
pub(super) fn run(
    kernel: Kernel,
    shape: &Shape,
    sequences: &[Sequence<'_>],
    dt_bias: &[f32],
    ssm_a: &[f32],
    conv_weight: &[f32],
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let tokens: usize = sequences
        .iter()
        .map(|(_, qkv, _, _)| qkv.len() / shape.width())
        .sum();
    let mut qkv = Vec::with_capacity(tokens * shape.width());
    let mut b = Vec::with_capacity(tokens * shape.heads);
    let mut a = Vec::with_capacity(tokens * shape.heads);
    let mut reads = Vec::with_capacity(shape.pieces.len() * sequences.len());
    let mut writes: Vec<&mut [f32]> = Vec::with_capacity(shape.pieces.len() * sequences.len());
    let mut pages = Vec::with_capacity(sequences.len());
    let mut queries = vec![0u32];
    let mut total = 0;
    for (read, rows, betas, alphas) in sequences {
        let count = rows.len() / shape.width();
        total += count;
        queries.push(total as u32);
        qkv.extend_from_slice(rows);
        b.extend_from_slice(betas);
        a.extend_from_slice(alphas);
        reads.extend(split_read(shape, read));
        pages.push(vec![0.0f32; shape.state_floats()]);
    }
    for page in pages.iter_mut() {
        writes.extend(split_write(shape, page));
    }
    let mut out = vec![0.0f32; tokens * shape.value_dim()];
    let mut conv = vec![0.0f32; shape.width()];
    // SAFETY: the caller passes a variant this CPU runs: the scalar entry on any CPU, the
    // AVX2 entry only where the features were detected.
    unsafe {
        kernel(
            &qkv,
            &b,
            &a,
            &mut out,
            DeltaNetLayer {
                dt_bias,
                a: ssm_a,
                conv_weight,
                n_heads: shape.heads,
                n_k_heads: shape.k_heads,
                head_dim: shape.head_dim,
                conv_kernel: shape.kernel,
                conv: &mut conv,
                eps: EPS,
            },
            &queries,
            StepPages::new(reads, writes, shape.pieces.len()),
        );
    }
    (out, pages)
}

/// Two sequences reading one shared page, as both variants and the reference take it.
pub(super) struct SharedPageScenario {
    pub read: Vec<f32>,
    pub qkv0: Vec<f32>,
    pub b0: Vec<f32>,
    pub a0: Vec<f32>,
    pub qkv1: Vec<f32>,
    pub b1: Vec<f32>,
    pub a1: Vec<f32>,
}

pub(super) fn shared_page(shape: &Shape, seed: u64) -> SharedPageScenario {
    let mut seed = seed;
    let read = random_vec(&mut seed, shape.state_floats());
    let (qkv0, b0, a0) = rows(shape, &mut seed, 2);
    let (qkv1, b1, a1) = rows(shape, &mut seed, 3);
    SharedPageScenario {
        read,
        qkv0,
        b0,
        a0,
        qkv1,
        b1,
        a1,
    }
}

/// Calls `kernel` over the shared-page scenario: both sequences read one page, and the
/// returns are the output rows, the two pages written and the shared page as it was before
/// the call.
pub(super) fn run_shared(
    kernel: Kernel,
    shape: &Shape,
    scenario: &SharedPageScenario,
    dt_bias: &[f32],
    ssm_a: &[f32],
    conv_weight: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let tokens = 5;
    let qkv = [scenario.qkv0.clone(), scenario.qkv1.clone()].concat();
    let b = [scenario.b0.clone(), scenario.b1.clone()].concat();
    let a = [scenario.a0.clone(), scenario.a1.clone()].concat();
    let mut out = vec![0.0f32; tokens * shape.value_dim()];
    let mut conv = vec![0.0f32; shape.width()];
    let mut write0 = vec![0.0f32; shape.state_floats()];
    let mut write1 = vec![0.0f32; shape.state_floats()];
    let mut reads = split_read(shape, &scenario.read);
    reads.extend(split_read(shape, &scenario.read));
    let mut writes = split_write(shape, &mut write0);
    writes.extend(split_write(shape, &mut write1));
    // SAFETY: the caller passes a variant this CPU runs: the scalar entry on any CPU, the
    // AVX2 entry only where the features were detected.
    unsafe {
        kernel(
            &qkv,
            &b,
            &a,
            &mut out,
            DeltaNetLayer {
                dt_bias,
                a: ssm_a,
                conv_weight,
                n_heads: shape.heads,
                n_k_heads: shape.k_heads,
                head_dim: shape.head_dim,
                conv_kernel: shape.kernel,
                conv: &mut conv,
                eps: EPS,
            },
            &[0, 2, 5],
            StepPages::new(reads, writes, shape.pieces.len()),
        );
    }
    (out, write0, write1, scenario.read.clone())
}

pub(super) fn close(got: &[f32], want: &[f32]) {
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-4, "{g} vs {w}");
    }
}
