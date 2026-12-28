use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::kernels;
use crate::layers::attention::{AttentionScratch, GatedAttention, KvCache};
use crate::layers::delta_net::{DeltaNetScratch, DeltaNetState, GatedDeltaNet};
use crate::layers::embed_head::EmbedHead;
use crate::layers::layernorm::RmsNorm;
use crate::layers::linear::Linear;
use crate::layers::rotary_embedding::RotaryEmbedding;
use crate::tokenizer::Tokenizer;
use crate::weights::{Tensor, Weights};

pub const MODEL_QWEN3_5_0_8B: &str =
    "unsloth/Qwen3.5-0.8B-GGUF@6ab461498e2023f6e3c1baea90a8f0fe38ab64d0:Qwen3.5-0.8B-Q4_K_M.gguf";

// The GGUF stores only the name of this rule (`tokenizer.ggml.pre` = "qwen35"), not the rule itself, so it is copied here from the model's tokenizer.json.
const PRE_TOKENIZER_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub fn tokenizer(gguf: &Gguf) -> Result<Tokenizer> {
    let pre = gguf.string("tokenizer.ggml.pre")?;
    if pre != "qwen35" {
        return Err(Error::Tokenizer(format!(
            "tokenizer.ggml.pre `{pre}`, only `qwen35` is supported"
        )));
    }
    Tokenizer::from_gguf(gguf, PRE_TOKENIZER_PATTERN)
}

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
        let architecture = gguf.string("general.architecture")?;
        if architecture != "qwen35" {
            return Err(Error::ModelConfig(format!(
                "general.architecture `{architecture}`, only `qwen35` is supported"
            )));
        }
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
}

enum Mixer<'a> {
    Attention(GatedAttention<'a>),
    Delta(GatedDeltaNet<'a>),
}

struct DecoderBlock<'a> {
    attn_norm: RmsNorm,
    mixer: Mixer<'a>,
    post_norm: RmsNorm,
    ffn_gate: Linear<'a>,
    ffn_up: Linear<'a>,
    ffn_down: Linear<'a>,
}

pub struct Qwen35<'a> {
    config: Qwen35Config,
    embed: EmbedHead<'a>,
    output_norm: RmsNorm,
    blocks: Vec<DecoderBlock<'a>>,
    n_attn: usize,
    n_delta: usize,
}

pub struct Qwen35Caches {
    // TODO(Phase 5): key/value cache precisions other than 16-bit (the default).
    pub kv: Vec<KvCache>,
    pub delta: Vec<DeltaNetState>,
}

impl Qwen35Caches {
    pub fn new(config: &Qwen35Config) -> Self {
        let mut kv = Vec::new();
        let mut delta = Vec::new();
        for i in 0..config.block_count {
            if config.uses_full_attention(i) {
                kv.push(KvCache::new(
                    config.attention_head_count_kv as usize,
                    config.attention_key_length as usize,
                ));
            } else {
                let head_dim = config.ssm_state_size as usize;
                let n_heads = config.ssm_time_step_rank as usize;
                let conv_width = (2 * config.ssm_group_count as usize + n_heads) * head_dim;
                delta.push(DeltaNetState::new(
                    n_heads,
                    head_dim,
                    conv_width,
                    config.ssm_conv_kernel as usize,
                ));
            }
        }
        Self { kv, delta }
    }
}

struct Scratch {
    normed: Vec<f32>,
    block_out: Vec<f32>,
    ffn_gate_out: Vec<f32>,
    ffn_up_out: Vec<f32>,
    attn: AttentionScratch,
    gdn: DeltaNetScratch,
}

impl Scratch {
    fn new(config: &Qwen35Config) -> Self {
        let n_gdn_heads = config.ssm_time_step_rank as usize;
        let gdn_head_dim = config.ssm_state_size as usize;
        Self {
            normed: vec![0.0; config.embedding_length as usize],
            block_out: vec![0.0; config.embedding_length as usize],
            ffn_gate_out: vec![0.0; config.feed_forward_length as usize],
            ffn_up_out: vec![0.0; config.feed_forward_length as usize],
            attn: AttentionScratch::new(
                config.attention_head_count as usize,
                config.attention_head_count_kv as usize,
                config.attention_key_length as usize,
            ),
            gdn: DeltaNetScratch::new(
                n_gdn_heads,
                gdn_head_dim,
                n_gdn_heads * gdn_head_dim,
                (2 * config.ssm_group_count as usize + n_gdn_heads) * gdn_head_dim,
            ),
        }
    }
}

fn check<'a>(
    weights: &'a Weights,
    name: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<Tensor<'a>> {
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

impl<'a> Qwen35<'a> {
    pub fn from_gguf(gguf: &Gguf, weights: &'a Weights) -> Result<Self> {
        let config = Qwen35Config::from_gguf(gguf)?;
        let embd = config.embedding_length as usize;
        let ffn = config.feed_forward_length as usize;
        let eps = config.attention_layer_norm_rms_epsilon;

        let embed = EmbedHead::new(weights.get("token_embd.weight")?);
        if embed.in_dim() != embd {
            return Err(Error::ModelConfig(format!(
                "`token_embd.weight` has {} input dimensions, expected {embd}",
                embed.in_dim()
            )));
        }

        let mut blocks = Vec::with_capacity(config.block_count as usize);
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
                let head_dim = config.ssm_state_size as usize;
                let n_heads = config.ssm_time_step_rank as usize;
                let n_k_heads = config.ssm_group_count as usize;
                let kernel = config.ssm_conv_kernel as usize;
                let conv_width = (2 * n_k_heads + n_heads) * head_dim;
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
        Ok(Self {
            config,
            embed,
            output_norm: RmsNorm::new(check(weights, "output_norm.weight", embd, 1)?, eps),
            blocks,
            n_attn,
            n_delta,
        })
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    pub fn forward(
        &self,
        tokens: &[u32],
        start_pos: u32,
        caches: &mut Qwen35Caches,
    ) -> Result<Vec<f32>> {
        assert!(!tokens.is_empty(), "forward needs at least one token");
        assert_eq!(caches.kv.len(), self.n_attn, "wrong number of kv caches");
        assert_eq!(
            caches.delta.len(),
            self.n_delta,
            "wrong number of delta states"
        );

        let mut s = Scratch::new(&self.config);
        let mut x = vec![0.0; self.config.embedding_length as usize];
        for (t, &token) in tokens.iter().enumerate() {
            let pos = start_pos + t as u32;
            self.embed.embed(&mut x, token);
            let mut kv_i = 0;
            let mut delta_i = 0;
            for block in &self.blocks {
                s.normed.copy_from_slice(&x);
                block.attn_norm.forward(&mut s.normed);
                match &block.mixer {
                    Mixer::Attention(a) => {
                        a.forward(
                            &mut s.block_out,
                            &s.normed,
                            pos,
                            &mut caches.kv[kv_i],
                            &mut s.attn,
                        );
                        kv_i += 1;
                    }
                    Mixer::Delta(d) => {
                        d.forward(
                            &mut s.block_out,
                            &s.normed,
                            &mut caches.delta[delta_i],
                            &mut s.gdn,
                        );
                        delta_i += 1;
                    }
                }
                for (v, o) in x.iter_mut().zip(&s.block_out) {
                    *v += o;
                }

                s.normed.copy_from_slice(&x);
                block.post_norm.forward(&mut s.normed);
                block.ffn_up.forward(&mut s.ffn_up_out, &s.normed);
                block.ffn_gate.forward(&mut s.ffn_gate_out, &s.normed);
                for (g, &u) in s.ffn_gate_out.iter_mut().zip(&s.ffn_up_out) {
                    *g = kernels::silu(*g) * u;
                }
                block.ffn_down.forward(&mut s.block_out, &s.ffn_gate_out);
                for (v, o) in x.iter_mut().zip(&s.block_out) {
                    *v += o;
                }
            }
        }

        self.output_norm.forward(&mut x);
        let mut logits = vec![0.0; self.embed.vocab_size()];
        self.embed.logits(&mut logits, &x);
        Ok(logits)
    }
}
