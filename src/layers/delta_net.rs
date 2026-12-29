use crate::engine::CacheStore;
use crate::engine::ForwardContext;
use crate::kernels;
use crate::layers::layernorm::RmsNorm;
use crate::layers::linear::Linear;

pub use crate::kernels::DeltaNetState;

pub struct DeltaNetScratch {
    n_heads: usize,
    width: usize,
    value_dim: usize,
    qkv: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    conv: Vec<f32>,
    o: Vec<f32>,
}

impl DeltaNetScratch {
    pub fn new(n_heads: usize, head_dim: usize, value_dim: usize, conv_width: usize) -> Self {
        assert_eq!(n_heads * head_dim, value_dim);
        Self {
            n_heads,
            width: conv_width,
            value_dim,
            qkv: Vec::new(),
            z: Vec::new(),
            alpha: Vec::new(),
            beta: Vec::new(),
            conv: vec![0.0; conv_width],
            o: Vec::new(),
        }
    }

    pub fn bytes_per_token(&self) -> usize {
        4 * (self.width + 2 * self.value_dim + 2 * self.n_heads)
    }

    pub(crate) fn fit(&mut self, tokens: usize) {
        self.qkv.resize(tokens * self.width, 0.0);
        self.z.resize(tokens * self.value_dim, 0.0);
        self.alpha.resize(tokens * self.n_heads, 0.0);
        self.beta.resize(tokens * self.n_heads, 0.0);
        self.o.resize(tokens * self.value_dim, 0.0);
    }
}

pub struct GatedDeltaNet {
    pub qkv: Linear,
    pub gate: Linear,
    pub alpha: Linear,
    pub beta: Linear,
    pub out: Linear,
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

impl GatedDeltaNet {
    /// One layer over the whole step: the projections run for every token, then each sequence's state
    /// is brought forward through its tokens in order, read from the page before the step and written
    /// to its other page. `state` is this layer's state group and its index in it.
    pub fn forward(
        &self,
        out: &mut [f32],
        x: &[f32],
        ctx: &ForwardContext,
        caches: &mut CacheStore<'_>,
        state: (usize, usize),
        s: &mut DeltaNetScratch,
    ) {
        debug_assert_eq!(self.conv_width, s.width);
        s.fit(ctx.tokens.len());
        self.qkv.forward(&mut s.qkv, x, ctx.tokens.len());
        self.gate.forward(&mut s.z, x, ctx.tokens.len());
        self.alpha.forward(&mut s.alpha, x, ctx.tokens.len());
        self.beta.forward(&mut s.beta, x, ctx.tokens.len());
        kernels::cpu_gdn_attention_core(
            &s.qkv,
            &s.beta,
            &s.alpha,
            &mut s.o,
            kernels::GdnAttention {
                dt_bias: &self.dt_bias,
                a: &self.a,
                conv_weight: &self.conv_weight,
                n_heads: self.n_heads,
                n_k_heads: self.n_k_heads,
                head_dim: self.head_dim,
                conv_kernel: self.conv_kernel,
                conv: &mut s.conv,
                eps: self.eps,
                state,
            },
            ctx,
            caches,
        );
        for (head, gate) in
            s.o.chunks_exact_mut(self.head_dim)
                .zip(s.z.chunks_exact(self.head_dim))
        {
            self.norm.forward(head);
            for (value, &z) in head.iter_mut().zip(gate) {
                *value *= kernels::silu(z);
            }
        }
        self.out.forward(out, &s.o, ctx.tokens.len());
    }
}
