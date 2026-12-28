pub mod qwen35;

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::models::qwen35::{Qwen35, Qwen35Caches, Qwen35Config};
use crate::tokenizer::Tokenizer;
use crate::weights::Weights;

pub enum Model<'a> {
    Qwen35(Qwen35<'a>),
}

impl<'a> Model<'a> {
    pub fn from_gguf(gguf: &Gguf, weights: &'a Weights) -> Result<Self> {
        match gguf.string("general.architecture")? {
            "qwen35" => {
                let config = Qwen35Config::from_gguf(gguf)?;
                Ok(Self::Qwen35(Qwen35::new(config, weights)?))
            }
            architecture => Err(Error::ModelConfig(format!(
                "general.architecture `{architecture}`, only `qwen35` is supported"
            ))),
        }
    }

    pub fn forward(
        &self,
        tokens: &[u32],
        start_pos: u32,
        caches: &mut Qwen35Caches,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Qwen35(model) => model.forward(tokens, start_pos, caches),
        }
    }

    pub fn tokenizer(&self, gguf: &Gguf) -> Result<Tokenizer> {
        match self {
            Self::Qwen35(_) => qwen35::tokenizer(gguf),
        }
    }
}
