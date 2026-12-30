use crate::engine::CacheSpec;
use crate::engine::CacheStore;
use crate::engine::ForwardContext;
use crate::error::Error;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::kernels;
use crate::layers::attention::AttentionScratch;
use crate::layers::attention::GatedAttention;
use crate::layers::delta_net::DeltaNetScratch;
use crate::layers::delta_net::DeltaNetState;
use crate::layers::delta_net::GatedDeltaNet;
use crate::layers::embed_head::EmbedHead;
use crate::layers::layernorm::RmsNorm;
use crate::layers::linear::Linear;
use crate::layers::rotary_embedding::RotaryEmbedding;
use crate::models::Model;
use crate::models::ModelInfo;
use crate::weights::Tensor;
use crate::weights::Weights;

pub const MODEL_QWEN3_5_0_8B: &str =
    "unsloth/Qwen3.5-0.8B-GGUF@6ab461498e2023f6e3c1baea90a8f0fe38ab64d0:Qwen3.5-0.8B-Q4_K_M.gguf";

pub struct Qwen35Config {
    pub block_count: u32,
    pub context_length: u32,
    pub embedding_length: u32,
    pub feed_forward_length: u32,
    pub attention_head_count: u32,
    pub attention_head_count_kv: u32,
    pub attention_key_length: u32,
    pub attention_value_length: u32,
    pub rope_dimension_sections: Vec<i32>,
    pub rope_dimension_count: u32,
    pub rope_freq_base: f32,
    pub attention_layer_norm_rms_epsilon: f32,
    pub ssm_conv_kernel: u32,
    pub ssm_state_size: u32,
    pub ssm_group_count: u32,
    pub ssm_time_step_rank: u32,
    pub ssm_inner_size: u32,
    /// Every Nth layer uses full attention; the others are linear-attention (gated delta net) layers.
    pub full_attention_interval: u32,
    pub eos_token_id: u32,
}

impl Qwen35Config {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        Ok(Self {
            block_count: gguf.u32("qwen35.block_count")?,
            context_length: gguf.u32("qwen35.context_length")?,
            embedding_length: gguf.u32("qwen35.embedding_length")?,
            feed_forward_length: gguf.u32("qwen35.feed_forward_length")?,
            attention_head_count: gguf.u32("qwen35.attention.head_count")?,
            attention_head_count_kv: gguf.u32("qwen35.attention.head_count_kv")?,
            attention_key_length: gguf.u32("qwen35.attention.key_length")?,
            attention_value_length: gguf.u32("qwen35.attention.value_length")?,
            rope_dimension_sections: gguf.i32_array("qwen35.rope.dimension_sections")?,
            rope_dimension_count: gguf.u32("qwen35.rope.dimension_count")?,
            rope_freq_base: gguf.f32("qwen35.rope.freq_base")?,
            attention_layer_norm_rms_epsilon: gguf
                .f32("qwen35.attention.layer_norm_rms_epsilon")?,
            ssm_conv_kernel: gguf.u32("qwen35.ssm.conv_kernel")?,
            ssm_state_size: gguf.u32("qwen35.ssm.state_size")?,
            ssm_group_count: gguf.u32("qwen35.ssm.group_count")?,
            ssm_time_step_rank: gguf.u32("qwen35.ssm.time_step_rank")?,
            ssm_inner_size: gguf.u32("qwen35.ssm.inner_size")?,
            full_attention_interval: gguf.u32("qwen35.full_attention_interval")?,
            eos_token_id: gguf.u32("tokenizer.ggml.eos_token_id")?,
        })
    }

    fn uses_full_attention(&self, layer: u32) -> bool {
        (layer + 1).is_multiple_of(self.full_attention_interval)
    }

    fn delta_heads(&self) -> usize {
        self.ssm_time_step_rank as usize
    }

    fn delta_head_dim(&self) -> usize {
        self.ssm_state_size as usize
    }

    fn delta_conv_width(&self) -> usize {
        (2 * self.ssm_group_count as usize + self.delta_heads()) * self.delta_head_dim()
    }
}

enum Mixer {
    Attention(GatedAttention),
    Delta(GatedDeltaNet),
}

struct DecoderBlock {
    attn_norm: RmsNorm,
    mixer: Mixer,
    post_norm: RmsNorm,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
}

struct Scratch {
    tokens: usize,
    hidden: usize,
    ffn: usize,
    x: Vec<f32>,
    normed: Vec<f32>,
    block_out: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    attn: AttentionScratch,
    gdn: DeltaNetScratch,
}

impl Scratch {
    fn new(config: &Qwen35Config) -> Self {
        Self {
            tokens: 0,
            hidden: config.embedding_length as usize,
            ffn: config.feed_forward_length as usize,
            x: Vec::new(),
            normed: Vec::new(),
            block_out: Vec::new(),
            ffn_gate: Vec::new(),
            ffn_up: Vec::new(),
            attn: AttentionScratch::new(
                config.attention_head_count as usize,
                config.attention_head_count_kv as usize,
                config.attention_key_length as usize,
            ),
            gdn: DeltaNetScratch::new(
                config.delta_heads(),
                config.delta_head_dim(),
                config.ssm_inner_size as usize,
                config.delta_conv_width(),
            ),
        }
    }

    pub(crate) fn fit(&mut self, tokens: usize) {
        self.x.resize(tokens * self.hidden, 0.0);
        self.normed.resize(tokens * self.hidden, 0.0);
        self.block_out.resize(tokens * self.hidden, 0.0);
        self.ffn_gate.resize(tokens * self.ffn, 0.0);
        self.ffn_up.resize(tokens * self.ffn, 0.0);
        self.attn.fit(tokens);
        self.gdn.fit(tokens);
        self.tokens = tokens;
    }

    fn bytes_per_token(&self) -> usize {
        4 * (3 * self.hidden + 2 * self.ffn)
            + self.attn.bytes_per_token()
            + self.gdn.bytes_per_token()
    }
}

pub struct Qwen35 {
    config: Qwen35Config,
    embed: EmbedHead,
    output_norm: RmsNorm,
    blocks: Vec<DecoderBlock>,
    n_attn: usize,
    n_delta: usize,
    scratch: Scratch,
    model_bytes: u64,
}

impl Qwen35 {
    pub fn new(config: Qwen35Config, weights: &Weights) -> Result<Self> {
        if config.full_attention_interval == 0
            || config.full_attention_interval > config.block_count
            || config.context_length < 2
            || config.embedding_length == 0
            || config.feed_forward_length == 0
            || config.attention_head_count == 0
            || config.attention_head_count_kv == 0
            || !config
                .attention_head_count
                .is_multiple_of(config.attention_head_count_kv)
            || config.attention_key_length != config.attention_value_length
            || config.rope_dimension_count == 0
            || config.rope_dimension_count > config.attention_key_length
            || !config.rope_dimension_count.is_multiple_of(2)
            || config.ssm_conv_kernel < 2
            || config.ssm_time_step_rank == 0
            || config.ssm_group_count != config.ssm_time_step_rank
            || config.ssm_state_size == 0
            || config.ssm_time_step_rank.checked_mul(config.ssm_state_size)
                != Some(config.ssm_inner_size)
        {
            return Err(Error::ModelConfig(
                "unsupported Qwen3.5 layer geometry".into(),
            ));
        }
        let embd = config.embedding_length as usize;
        let ffn = config.feed_forward_length as usize;
        let eps = config.attention_layer_norm_rms_epsilon;

        let embed = EmbedHead::new(weights.get("token_embd.weight")?);
        if config.eos_token_id as usize >= embed.vocab_size()
            || embed.vocab_size() > u32::MAX as usize
        {
            return Err(Error::ModelConfig(
                "invalid vocabulary size or EOS token".into(),
            ));
        }
        if embed.in_dim() != embd {
            return Err(Error::ModelConfig(format!(
                "`token_embd.weight` has {} input dimensions, expected {embd}",
                embed.in_dim()
            )));
        }

        let mut blocks = Vec::new();
        for i in 0..config.block_count {
            let name = |suffix: &str| format!("blk.{i}.{suffix}");
            let mixer = if config.uses_full_attention(i) {
                let head_dim = config.attention_key_length as usize;
                let n_heads = config.attention_head_count as usize;
                let n_kv = config.attention_head_count_kv as usize;
                Mixer::Attention(GatedAttention {
                    q: Linear::new(check(
                        weights,
                        &name("attn_q.weight"),
                        embd,
                        n_heads * 2 * head_dim,
                    )?),
                    k: Linear::new(check(
                        weights,
                        &name("attn_k.weight"),
                        embd,
                        n_kv * head_dim,
                    )?),
                    v: Linear::new(check(
                        weights,
                        &name("attn_v.weight"),
                        embd,
                        n_kv * head_dim,
                    )?),
                    out: Linear::new(check(
                        weights,
                        &name("attn_output.weight"),
                        n_heads * head_dim,
                        embd,
                    )?),
                    q_norm: RmsNorm::new(
                        check(weights, &name("attn_q_norm.weight"), head_dim, 1)?,
                        eps,
                    ),
                    k_norm: RmsNorm::new(
                        check(weights, &name("attn_k_norm.weight"), head_dim, 1)?,
                        eps,
                    ),
                    rope: RotaryEmbedding::new(
                        config.rope_dimension_count as usize,
                        config.rope_freq_base,
                    ),
                    n_heads,
                    n_kv_heads: n_kv,
                    head_dim,
                })
            } else {
                let head_dim = config.delta_head_dim();
                let n_heads = config.delta_heads();
                let n_k_heads = config.ssm_group_count as usize;
                let kernel = config.ssm_conv_kernel as usize;
                let conv_width = config.delta_conv_width();
                Mixer::Delta(GatedDeltaNet {
                    qkv: Linear::new(check(weights, &name("attn_qkv.weight"), embd, conv_width)?),
                    gate: Linear::new(check(
                        weights,
                        &name("attn_gate.weight"),
                        embd,
                        n_heads * head_dim,
                    )?),
                    alpha: Linear::new(check(weights, &name("ssm_alpha.weight"), embd, n_heads)?),
                    beta: Linear::new(check(weights, &name("ssm_beta.weight"), embd, n_heads)?),
                    out: Linear::new(check(
                        weights,
                        &name("ssm_out.weight"),
                        n_heads * head_dim,
                        embd,
                    )?),
                    dt_bias: f32_vec(weights, &name("ssm_dt.bias"), n_heads)?,
                    a: f32_vec(weights, &name("ssm_a"), n_heads)?,
                    conv_weight: f32_vec(weights, &name("ssm_conv1d.weight"), kernel * conv_width)?,
                    norm: RmsNorm::new(check(weights, &name("ssm_norm.weight"), head_dim, 1)?, eps),
                    n_heads,
                    n_k_heads,
                    head_dim,
                    conv_kernel: kernel,
                    conv_width,
                    eps,
                })
            };
            blocks.push(DecoderBlock {
                attn_norm: RmsNorm::new(check(weights, &name("attn_norm.weight"), embd, 1)?, eps),
                mixer,
                post_norm: RmsNorm::new(
                    check(weights, &name("post_attention_norm.weight"), embd, 1)?,
                    eps,
                ),
                ffn_gate: Linear::new(check(weights, &name("ffn_gate.weight"), embd, ffn)?),
                ffn_up: Linear::new(check(weights, &name("ffn_up.weight"), embd, ffn)?),
                ffn_down: Linear::new(check(weights, &name("ffn_down.weight"), ffn, embd)?),
            });
        }

        let n_attn = blocks
            .iter()
            .filter(|b| matches!(b.mixer, Mixer::Attention(_)))
            .count();
        let n_delta = blocks.len() - n_attn;
        let scratch = Scratch::new(&config);
        Ok(Self {
            config,
            embed,
            output_norm: RmsNorm::new(check(weights, "output_norm.weight", embd, 1)?, eps),
            blocks,
            n_attn,
            n_delta,
            scratch,
            model_bytes: weights.bytes(),
        })
    }
}

impl Model for Qwen35 {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            context_length: self.config.context_length,
            eos_token_id: self.config.eos_token_id,
            vocab_size: self.embed.vocab_size() as u32,
            step_bytes_per_token: self.scratch.bytes_per_token(),
            model_bytes: self.model_bytes,
        }
    }

    fn cache_specs(&self) -> Vec<CacheSpec> {
        let mut specs = Vec::new();
        if self.n_attn > 0 {
            specs.push(CacheSpec::FullAttention {
                layers: self.n_attn,
                kv_heads: self.config.attention_head_count_kv as usize,
                head_dim: self.config.attention_key_length as usize,
            });
        }
        // Each delta layer has its own state page spanning one or more KV blocks.
        if self.n_delta > 0 {
            let bytes_per_sequence = 4 * DeltaNetState::floats(
                self.config.delta_heads(),
                self.config.delta_head_dim(),
                self.config.delta_conv_width(),
                self.config.ssm_conv_kernel as usize,
            );
            for _ in 0..self.n_delta {
                specs.push(CacheSpec::RecurrentState {
                    layers: 1,
                    bytes_per_sequence,
                });
            }
        }
        specs
    }

    fn forward(&mut self, ctx: &ForwardContext, caches: &mut CacheStore<'_>, logits: &mut [f32]) {
        let tokens = ctx.tokens.len();
        let hidden = self.config.embedding_length as usize;
        let vocab = self.embed.vocab_size();
        assert_eq!(
            logits.len(),
            ctx.logits_indices.len() * vocab,
            "logits holds {} values, not one row of {vocab} per index",
            logits.len()
        );
        let Self {
            scratch,
            embed,
            output_norm,
            blocks,
            ..
        } = self;
        scratch.fit(tokens);
        for (i, &token) in ctx.tokens.iter().enumerate() {
            embed.embed(&mut scratch.x[i * hidden..][..hidden], token);
        }
        let mut kv_i = 0;
        let mut delta_i = 0;
        for block in blocks.iter() {
            for i in 0..tokens {
                let normed = &mut scratch.normed[i * hidden..][..hidden];
                normed.copy_from_slice(&scratch.x[i * hidden..][..hidden]);
                block.attn_norm.forward(normed);
            }
            match &block.mixer {
                Mixer::Attention(a) => {
                    a.forward(
                        &mut scratch.block_out,
                        &scratch.normed,
                        ctx,
                        caches,
                        kv_i,
                        &mut scratch.attn,
                    );
                    kv_i += 1;
                }
                Mixer::Delta(d) => {
                    d.forward(
                        &mut scratch.block_out,
                        &scratch.normed,
                        ctx,
                        caches,
                        (delta_i, 0),
                        &mut scratch.gdn,
                    );
                    delta_i += 1;
                }
            }
            for i in 0..tokens {
                add(
                    &mut scratch.x[i * hidden..][..hidden],
                    &scratch.block_out[i * hidden..][..hidden],
                );
            }

            for i in 0..tokens {
                let normed = &mut scratch.normed[i * hidden..][..hidden];
                normed.copy_from_slice(&scratch.x[i * hidden..][..hidden]);
                block.post_norm.forward(normed);
            }
            block
                .ffn_up
                .forward(&mut scratch.ffn_up, &scratch.normed, tokens);
            block
                .ffn_gate
                .forward(&mut scratch.ffn_gate, &scratch.normed, tokens);
            for (g, &u) in scratch.ffn_gate.iter_mut().zip(&scratch.ffn_up) {
                *g = kernels::silu(*g) * u;
            }
            block
                .ffn_down
                .forward(&mut scratch.block_out, &scratch.ffn_gate, tokens);
            for i in 0..tokens {
                add(
                    &mut scratch.x[i * hidden..][..hidden],
                    &scratch.block_out[i * hidden..][..hidden],
                );
            }
        }
        let rows = ctx.logits_indices.len();
        if rows > 0 {
            let selected = &mut scratch.normed[..rows * hidden];
            for (row, &index) in selected.chunks_exact_mut(hidden).zip(ctx.logits_indices) {
                row.copy_from_slice(&scratch.x[index as usize * hidden..][..hidden]);
                output_norm.forward(row);
            }
            embed.logits(logits, selected, rows);
        }
    }
}

fn add(x: &mut [f32], o: &[f32]) {
    for (v, o) in x.iter_mut().zip(o) {
        *v += o;
    }
}

fn check(weights: &Weights, name: &str, in_dim: usize, out_dim: usize) -> Result<Tensor> {
    let t = weights.get(name)?;
    if t.in_dim() != in_dim || t.out_dim() != out_dim {
        return Err(Error::ModelConfig(format!(
            "`{name}` is {}x{}, expected {in_dim}x{out_dim}",
            t.in_dim(),
            t.out_dim()
        )));
    }
    Ok(t)
}

fn f32_vec(weights: &Weights, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = weights.get(name)?;
    if t.in_dim() * t.out_dim() != len {
        return Err(Error::ModelConfig(format!(
            "`{name}` holds {} values, expected {len}",
            t.in_dim() * t.out_dim()
        )));
    }
    let mut out = vec![0.0; len];
    kernels::dequantize(t.bytes(), t.format(), &mut out);
    Ok(out)
}
