use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::tokenizer::Tokenizer;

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
}
