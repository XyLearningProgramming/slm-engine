use crate::engine::{CacheStore, ForwardContext};
use crate::kernels;
use crate::layers::layernorm::RmsNorm;
use crate::layers::linear::Linear;

/// One sequence's recurrent state in one layer: the per-head matrices and the convolution
/// window, cut out of a state block.
pub struct DeltaNetState<'a> {
    ssm: &'a mut [f32],
    conv: &'a mut [f32],
}

impl<'a> DeltaNetState<'a> {
    pub fn floats(n_heads: usize, head_dim: usize, conv_width: usize, conv_kernel: usize) -> usize {
        n_heads * head_dim * head_dim + (conv_kernel - 1) * conv_width
    }

    fn new(
        block: &'a mut [f32],
        n_heads: usize,
        head_dim: usize,
        conv_width: usize,
        conv_kernel: usize,
    ) -> Self {
        let (ssm, conv) = block.split_at_mut(n_heads * head_dim * head_dim);
        assert_eq!(conv.len(), (conv_kernel - 1) * conv_width);
        Self { ssm, conv }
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
    /// before the step in one block and writes the new state into its other block, so the state
    /// from before the step stays untouched. `layer` is this layer's index among the delta
    /// layers.
    pub fn forward(
        &self,
        out: &mut [f32],
        x: &[f32],
        ctx: &ForwardContext,
        caches: &mut CacheStore<'_>,
        layer: usize,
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
            let (read, write) = ctx.state_blocks_of(b);
            let (previous, block) = caches.state_pair(layer, read, write);
            let mut state = DeltaNetState::new(
                block,
                self.n_heads,
                self.head_dim,
                self.conv_width,
                self.conv_kernel,
            );
            let previous = DeltaNetState::new(
                previous,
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
        let alphas = &s.alpha[i * s.n_heads..][..s.n_heads];
        let betas = &s.beta[i * s.n_heads..][..s.n_heads];

        let (previous, starts_the_step) = previous;
        let windows = if starts_the_step {
            &previous.conv[..]
        } else {
            &state.conv[..]
        };
        let conv = &mut s.conv[..];
        for c in 0..width {
            let mut acc = 0.0f32;
            for j in 0..kernel {
                let input = if j + 1 < kernel {
                    windows[j * width + c]
                } else {
                    qkv[c]
                };
                acc += self.conv_weight[c * kernel + j] * input;
            }
            conv[c] = kernels::silu(acc);
        }
        if starts_the_step {
            state.conv.copy_from_slice(&previous.conv[..]);
        }
        state.conv.copy_within(width.., 0);
        state.conv[(kernel - 2) * width..].copy_from_slice(qkv);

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
            let m = &mut state.ssm[h * hd * hd..][..hd * hd];
            let beta = kernels::sigmoid(betas[h]);
            let decay = (self.a[h] * kernels::softplus(alphas[h] + self.dt_bias[h])).exp();
            if starts_the_step {
                let old = &previous.ssm[h * hd * hd..][..hd * hd];
                for (value, &old) in m.iter_mut().zip(old) {
                    *value = decay * old;
                }
            } else {
                for value in m.iter_mut() {
                    *value *= decay;
                }
            }
            for j in 0..hd {
                let mut sum = 0.0f64;
                for i in 0..hd {
                    sum += f64::from(m[j * hd + i] * k[i]);
                }
                s.delta[j] = (v[j] - sum as f32) * beta;
            }
            for j in 0..hd {
                let d = s.delta[j];
                for i in 0..hd {
                    m[j * hd + i] += k[i] * d;
                }
            }
            for j in 0..hd {
                let mut sum = 0.0f64;
                for i in 0..hd {
                    sum += f64::from(m[j * hd + i] * q[i]);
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
