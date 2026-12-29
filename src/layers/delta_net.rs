use crate::engine::{CacheStore, ForwardContext};
use crate::kernels;
use crate::layers::layernorm::RmsNorm;
use crate::layers::linear::Linear;

/// Part of a state piece that lies in one pool block; the piece may run on into the next
/// block, which is `rest`.
struct Piece<'a> {
    first: &'a mut [f32],
    rest: &'a mut [f32],
}

impl Piece<'_> {
    fn get(&self, i: usize) -> f32 {
        if i < self.first.len() {
            self.first[i]
        } else {
            self.rest[i - self.first.len()]
        }
    }

    fn set(&mut self, i: usize, value: f32) {
        if i < self.first.len() {
            self.first[i] = value;
        } else {
            self.rest[i - self.first.len()] = value;
        }
    }

    fn parts(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.first[..], &mut self.rest[..])
    }
}

/// One sequence's recurrent state in one layer: the layer's floats, split into the pieces that
/// fit the pool blocks of the state page. A piece may run from one block into the next.
pub struct DeltaNetState<'a> {
    chunks: &'a mut [&'a mut [f32]],
    chunk: usize,
    n_heads: usize,
    head_dim: usize,
    conv_width: usize,
    conv_kernel: usize,
}

impl<'a> DeltaNetState<'a> {
    /// The floats of one sequence's state in one layer.
    pub fn floats(n_heads: usize, head_dim: usize, conv_width: usize, conv_kernel: usize) -> usize {
        n_heads * head_dim * head_dim + (conv_kernel - 1) * conv_width
    }

    fn new(
        chunks: &'a mut [&'a mut [f32]],
        n_heads: usize,
        head_dim: usize,
        conv_width: usize,
        conv_kernel: usize,
    ) -> Self {
        let chunk = chunks.first().map_or(0, |c| c.len());
        assert!(
            chunks.iter().all(|c| c.len() <= chunk),
            "a state page's blocks hold equally many floats"
        );
        Self {
            chunks,
            chunk,
            n_heads,
            head_dim,
            conv_width,
            conv_kernel,
        }
    }

    fn conv_offset(&self) -> usize {
        self.n_heads * self.head_dim * self.head_dim
    }

    fn conv_len(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_width
    }

    /// The `len` floats at `offset`.
    fn piece(&mut self, offset: usize, len: usize) -> Piece<'_> {
        let (block, at) = (offset / self.chunk, offset % self.chunk);
        let first_len = (self.chunk - at).min(len);
        let (before, after) = self.chunks.split_at_mut(block + 1);
        let first = &mut before[block][at..at + first_len];
        let rest = if first_len < len {
            &mut after[0][..len - first_len]
        } else {
            &mut []
        };
        Piece { first, rest }
    }

    fn at(&self, offset: usize) -> f32 {
        self.chunks[offset / self.chunk][offset % self.chunk]
    }

    /// The `head_dim` floats at `offset`, which may run from one block into the next.
    fn row(&self, offset: usize) -> (&[f32], &[f32]) {
        let (block, at) = (offset / self.chunk, offset % self.chunk);
        let first = &self.chunks[block][at..];
        if at + self.head_dim <= self.chunk {
            (&first[..self.head_dim], &[])
        } else {
            (
                first,
                &self.chunks[block + 1][..self.head_dim - first.len()],
            )
        }
    }
}

pub struct DeltaNetScratch {
    tokens: usize,
    n_heads: usize,
    width: usize,
    value_dim: usize,
    qkv: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    conv: Vec<f32>,
    o: Vec<f32>,
    delta: Vec<f32>,
}

impl DeltaNetScratch {
    pub fn new(n_heads: usize, head_dim: usize, value_dim: usize, conv_width: usize) -> Self {
        Self {
            tokens: 0,
            n_heads,
            width: conv_width,
            value_dim,
            qkv: Vec::new(),
            z: Vec::new(),
            alpha: Vec::new(),
            beta: Vec::new(),
            conv: vec![0.0; conv_width],
            o: Vec::new(),
            delta: vec![0.0; head_dim],
        }
    }

    /// The bytes one more token in a step needs here.
    pub fn bytes_per_token(&self) -> usize {
        4 * (self.width + 2 * self.value_dim + 2 * self.n_heads)
    }

    pub(crate) fn fit(&mut self, tokens: usize) {
        self.qkv.resize(tokens * self.width, 0.0);
        self.z.resize(tokens * self.value_dim, 0.0);
        self.alpha.resize(tokens * self.n_heads, 0.0);
        self.beta.resize(tokens * self.n_heads, 0.0);
        self.o.resize(tokens * self.value_dim, 0.0);
        self.tokens = tokens;
    }
}

pub struct GatedDeltaNet<'a> {
    pub qkv: Linear<'a>,
    pub gate: Linear<'a>,
    pub alpha: Linear<'a>,
    pub beta: Linear<'a>,
    pub out: Linear<'a>,
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,
    pub conv_weight: Vec<f32>,
    pub norm: RmsNorm,
    pub n_heads: usize,
    pub n_k_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub conv_width: usize,
    pub eps: f32,
}

impl GatedDeltaNet<'_> {
    /// One layer over the whole step: the projections run for every token, then each sequence's
    /// state is brought forward through its tokens in order. A sequence reads the state from
    /// before the step in one page and writes the new state into its other page, so the state
    /// from before the step stays untouched. `state` is this layer's state group and its
    /// index in it.
    pub fn forward(
        &self,
        out: &mut [f32],
        x: &[f32],
        ctx: &ForwardContext,
        caches: &mut CacheStore<'_>,
        state: (usize, usize),
        s: &mut DeltaNetScratch,
    ) {
        s.fit(ctx.tokens.len());
        self.qkv.forward(&mut s.qkv, x, ctx.tokens.len());
        self.gate.forward(&mut s.z, x, ctx.tokens.len());
        self.alpha.forward(&mut s.alpha, x, ctx.tokens.len());
        self.beta.forward(&mut s.beta, x, ctx.tokens.len());
        for b in 0..ctx.sequences() {
            let first = ctx.queries[b] as usize;
            let last = ctx.queries[b + 1] as usize;
            if first == last {
                continue;
            }
            let (read, write) = ctx.state_blocks_of(b, state.0);
            let (mut previous_chunks, mut block_chunks) =
                caches.state_pair(state.0, state.1, read, write);
            let mut state = DeltaNetState::new(
                &mut block_chunks,
                self.n_heads,
                self.head_dim,
                self.conv_width,
                self.conv_kernel,
            );
            let previous = DeltaNetState::new(
                &mut previous_chunks,
                self.n_heads,
                self.head_dim,
                self.conv_width,
                self.conv_kernel,
            );
            for i in first..last {
                self.token(&mut state, (&previous, i == first), s, i);
            }
        }
        self.out.forward(out, &s.o, ctx.tokens.len());
    }

    fn token(
        &self,
        state: &mut DeltaNetState<'_>,
        previous: (&DeltaNetState<'_>, bool),
        s: &mut DeltaNetScratch,
        i: usize,
    ) {
        let hd = self.head_dim;
        let key_dim = self.n_k_heads * hd;
        let width = self.conv_width;
        let kernel = self.conv_kernel;
        let qkv = &s.qkv[i * width..][..width];
        let z = &s.z[i * s.value_dim..][..s.value_dim];
        let alphas = &s.alpha[i * s.n_heads..][..self.n_heads];
        let betas = &s.beta[i * s.n_heads..][..self.n_heads];

        let (previous, starts_the_step) = previous;
        let conv_len = state.conv_len();
        let conv_offset = state.conv_offset();
        let window_in_previous = starts_the_step;
        let conv = &mut s.conv[..];
        for (c, ((out, x), weights)) in conv
            .iter_mut()
            .zip(&qkv[..width])
            .zip(self.conv_weight.chunks_exact(kernel))
            .enumerate()
        {
            let mut acc = 0.0f32;
            for (j, &weight) in weights.iter().enumerate() {
                let input = if j + 1 < kernel {
                    let at = conv_offset + j * width + c;
                    if window_in_previous {
                        previous.at(at)
                    } else {
                        state.at(at)
                    }
                } else {
                    *x
                };
                acc += weight * input;
            }
            *out = kernels::silu(acc);
        }
        let qkv = &qkv[..width];
        let mut window = state.piece(conv_offset, conv_len);
        if window_in_previous {
            for at in 0..conv_len {
                let old = previous.at(conv_offset + at);
                window.set(at, old);
            }
        }
        for at in 0..conv_len - width {
            let moved = window.get(at + width);
            window.set(at, moved);
        }
        for (c, &x) in qkv.iter().enumerate() {
            window.set(conv_len - width + c, x);
        }

        for h in 0..self.n_k_heads {
            kernels::l2_norm(&mut conv[h * hd..][..hd], self.eps);
        }
        for h in 0..self.n_k_heads {
            kernels::l2_norm(&mut conv[key_dim + h * hd..][..hd], self.eps);
        }

        let scale = 1.0 / (hd as f32).sqrt();
        let o = &mut s.o[i * s.value_dim..][..s.value_dim];
        for h in 0..self.n_heads {
            let q = &conv[h * hd..][..hd];
            let k = &conv[key_dim + h * hd..][..hd];
            let v = &conv[2 * key_dim + h * hd..][..hd];
            let beta = kernels::sigmoid(betas[h]);
            let decay = (self.a[h] * kernels::softplus(alphas[h] + self.dt_bias[h])).exp();
            let offset = h * hd * hd;
            for (j, &v_j) in v.iter().enumerate() {
                let mut m = state.piece(offset + j * hd, hd);
                let (first, rest) = m.parts();
                if starts_the_step {
                    let (old_first, old_rest) = previous.row(offset + j * hd);
                    for (value, &old) in first.iter_mut().zip(old_first) {
                        *value = decay * old;
                    }
                    for (value, &old) in rest.iter_mut().zip(old_rest) {
                        *value = decay * old;
                    }
                } else {
                    for value in first.iter_mut() {
                        *value *= decay;
                    }
                    for value in rest.iter_mut() {
                        *value *= decay;
                    }
                }
                let mut sum = 0.0f64;
                for (i, &m) in first.iter().enumerate() {
                    sum += f64::from(m * k[i]);
                }
                for (i, &m) in rest.iter().enumerate() {
                    sum += f64::from(m * k[first.len() + i]);
                }
                let d = (v_j - sum as f32) * beta;
                s.delta[j] = d;
                for (value, &ki) in first.iter_mut().zip(k) {
                    *value += ki * d;
                }
                for (value, &ki) in rest.iter_mut().zip(&k[first.len()..]) {
                    *value += ki * d;
                }
            }
            for j in 0..hd {
                let row = state.row(offset + j * hd);
                let mut sum = 0.0f64;
                for (i, &m) in row.0.iter().enumerate() {
                    sum += f64::from(m * q[i]);
                }
                for (i, &m) in row.1.iter().enumerate() {
                    sum += f64::from(m * q[row.0.len() + i]);
                }
                o[h * hd + j] = sum as f32 * scale;
            }
        }

        for h in 0..self.n_heads {
            let head = &mut o[h * hd..][..hd];
            self.norm.forward(head);
            for j in 0..hd {
                head[j] *= kernels::silu(z[h * hd + j]);
            }
        }
    }
}
