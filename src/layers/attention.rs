use crate::engine::CacheStore;
use crate::engine::ForwardContext;
use crate::kernels;
use crate::kernels::KvView;
use crate::layers::layernorm::RmsNorm;
use crate::layers::linear::Linear;
use crate::layers::rotary_embedding::RotaryEmbedding;

pub struct AttentionScratch {
    tokens: usize,
    q_row: usize,
    kv_row: usize,
    out_row: usize,
    qg: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gated: Vec<f32>,
}

impl AttentionScratch {
    pub fn new(n_heads: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            tokens: 0,
            q_row: n_heads * 2 * head_dim,
            kv_row: n_kv_heads * head_dim,
            out_row: n_heads * head_dim,
            qg: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            gated: Vec::new(),
        }
    }

    pub(crate) fn fit(&mut self, tokens: usize) {
        self.qg.resize(tokens * self.q_row, 0.0);
        self.k.resize(tokens * self.kv_row, 0.0);
        self.v.resize(tokens * self.kv_row, 0.0);
        self.gated.resize(tokens * self.out_row, 0.0);
        self.tokens = tokens;
    }

    pub fn bytes_per_token(&self) -> usize {
        4 * (self.q_row + 2 * self.kv_row + self.out_row)
    }
}

pub struct GatedAttention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub rope: RotaryEmbedding,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl GatedAttention {
    /// One layer over the whole step: the projections run for every token, then each sequence attends over
    /// its own cache; `layer` is this layer's index among the attention layers.
    pub fn forward(
        &self,
        out: &mut [f32],
        x: &[f32],
        ctx: &ForwardContext,
        caches: &mut CacheStore<'_>,
        layer: usize,
        s: &mut AttentionScratch,
    ) {
        let tokens = ctx.tokens.len();
        let hd = self.head_dim;
        s.fit(tokens);
        self.q.forward(&mut s.qg, x, tokens);
        self.k.forward(&mut s.k, x, tokens);
        self.v.forward(&mut s.v, x, tokens);
        for i in 0..tokens {
            for h in 0..self.n_heads {
                self.q_norm
                    .forward(&mut s.qg[i * s.q_row + h * 2 * hd..][..hd]);
            }
            for h in 0..self.n_kv_heads {
                self.k_norm.forward(&mut s.k[i * s.kv_row + h * hd..][..hd]);
            }
            self.rope.apply_heads(
                &mut s.qg[i * s.q_row..][..s.q_row],
                &mut s.k[i * s.kv_row..][..s.kv_row],
                hd,
                ctx.positions[i],
            );
        }

        let layout = caches.layout();
        let (k, v) = caches.kv(layer);
        kernels::do_kv_cache_update(k, v, &layout, ctx.slot_mapping, &s.k, &s.v);
        kernels::cpu_attention_with_kv_cache(
            &mut s.gated,
            &s.qg,
            &KvView { k, v, layout },
            self.n_heads,
            ctx.queries,
            ctx.seq_lens,
            ctx.block_tables,
        );
        self.out.forward(out, &s.gated, tokens);
    }
}
