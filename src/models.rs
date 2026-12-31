pub mod qwen35;

use crate::engine::CacheSpec;
use crate::engine::CacheStore;
use crate::engine::ForwardContext;
use crate::error::Error;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::models::qwen35::Qwen35;
use crate::models::qwen35::Qwen35Config;
use crate::weights::Weights;

/// A loaded model: its layers, built from its config and the weights.
pub trait Model: Send {
    fn info(&self) -> ModelInfo;

    fn cache_specs(&self) -> Vec<CacheSpec>;

    /// Runs one step over the tokens in `ctx` and writes one row of `vocab_size` logits into
    /// `logits` for every entry of `ctx.logits_indices`.
    fn forward(&mut self, ctx: &ForwardContext, caches: &mut CacheStore<'_>, logits: &mut [f32]);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// The model's own name, the file's `general.name`.
    pub name: String,
    pub context_length: u32,
    pub eos_token_id: u32,
    pub vocab_size: u32,
    /// The bytes of step buffers one more token in a step needs.
    pub step_bytes_per_token: usize,
    pub model_bytes: u64,
}

/// A model's own config, which names the architecture it belongs to.
pub enum ModelConfig {
    Qwen35(Qwen35Config),
}

impl ModelConfig {
    /// Reads the config of the model that the file's `general.architecture` names.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        match gguf.string("general.architecture")? {
            "qwen35" => Ok(Self::Qwen35(Qwen35Config::from_gguf(gguf)?)),
            architecture => Err(Error::ModelConfig(format!(
                "general.architecture `{architecture}`, only `qwen35` is supported"
            ))),
        }
    }
}

pub fn from_config(config: ModelConfig, weights: &Weights) -> Result<Box<dyn Model>> {
    match config {
        ModelConfig::Qwen35(config) => Ok(Box::new(Qwen35::new(config, weights)?)),
    }
}
