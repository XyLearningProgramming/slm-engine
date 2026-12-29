use crate::error::Error;
use crate::error::Result;
use crate::gguf::Gguf;
use std::collections::BTreeMap;
use tokenizers::DecodeOptions;
use tokenizers::EncodeOptions;
use tokenizers::SplitDelimiterBehavior;
use tokenizers::decoders::ByteLevelDecoder;
use tokenizers::decoders::Decoder;
use tokenizers::models::bpe::BPE;
use tokenizers::models::bpe::BpeConfig;
use tokenizers::models::bpe::Merges;
use tokenizers::models::bpe::Vocab;
use tokenizers::pipeline::Model;
use tokenizers::pipeline::Normalizer;
use tokenizers::pipeline::PostProcessor;
use tokenizers::pipeline::PreTokenizer;
use tokenizers::pre_tokenizers::Split;
use tokenizers::pre_tokenizers::SplitPattern;
use tokenizers::vocab::AddedToken;
use tokenizers::vocab::AddedVocabulary;

const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const BYTE: i32 = 6;

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

/// The text-splitting rules named in `tokenizer.ggml.pre`; the GGUF stores the name, not the rule.
const SPLIT_RULES: &[(&str, &str)] = &[(
    "qwen35",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)];

impl Tokenizer {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        let pre = gguf.string("tokenizer.ggml.pre")?;
        let known: Vec<&str> = SPLIT_RULES.iter().map(|(name, _)| *name).collect();
        let pattern = SPLIT_RULES
            .iter()
            .find(|(name, _)| *name == pre)
            .map(|(_, pattern)| *pattern)
            .ok_or_else(|| {
                Error::Tokenizer(format!(
                    "tokenizer.ggml.pre `{pre}`, only {} is supported",
                    known.join(", ")
                ))
            })?;
        let model = gguf.string("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(Error::Tokenizer(format!(
                "tokenizer.ggml.model `{model}`, only `gpt2` is supported"
            )));
        }
        let tokens = gguf.string_array("tokenizer.ggml.tokens")?;
        let token_types = gguf.i32_array("tokenizer.ggml.token_type")?;
        let merges = gguf.string_array("tokenizer.ggml.merges")?;
        if tokens.len() != token_types.len() {
            return Err(Error::Tokenizer(
                "tokenizer.ggml.tokens and tokenizer.ggml.token_type have different lengths".into(),
            ));
        }

        let vocab_size = token_types
            .iter()
            .position(|&ty| ty != NORMAL && ty != BYTE)
            .unwrap_or(tokens.len());
        if token_types[vocab_size..]
            .iter()
            .any(|&ty| ty == NORMAL || ty == BYTE)
        {
            return Err(Error::Tokenizer(
                "the byte-level vocabulary is not a prefix of the token ids".into(),
            ));
        }
        let vocab: Vocab = tokens[..vocab_size]
            .iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), id as u32))
            .collect();

        let mut added_vocabulary = AddedVocabulary::new();
        added_vocabulary.add_tokens(
            tokens[vocab_size..]
                .iter()
                .zip(token_types[vocab_size..].iter().copied())
                .filter(|&(_, ty)| ty == CONTROL || ty == USER_DEFINED)
                .map(|(token, ty)| AddedToken::from(token.to_string(), ty == CONTROL)),
            vocab_size,
            |token: &str| vocab.get(token).copied(),
            None::<&Normalizer>,
        )?;

        let merges: Merges = merges
            .iter()
            .map(|merge| {
                let (left, right) = merge.split_once(' ').ok_or_else(|| {
                    Error::Tokenizer(format!("merge `{merge}` is not two tokens"))
                })?;
                Ok((left.to_string(), right.to_string()))
            })
            .collect::<Result<Merges>>()?;

        let mut config = BpeConfig::default();
        config.vocab = vocab;
        config.merges = merges;
        config.byte_level = true;
        let bpe = BPE::from_config(config)?;

        let inner = tokenizers::Tokenizer::from_parts(
            added_vocabulary,
            Vec::new(),
            None,
            PreTokenizer::Split(Split::new(
                SplitPattern::Regex(pattern.into()),
                SplitDelimiterBehavior::Isolated,
                false,
            )?),
            Model::BPE(bpe),
            PostProcessor::default(),
            Some(Decoder::ByteLevel(ByteLevelDecoder::new())),
            BTreeMap::new(),
            None,
            None,
        );
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut encodings = self.inner.encode(text, &EncodeOptions::default()).wait()?;
        Ok(encodings.remove(0).ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(self.inner.decode(ids, &DecodeOptions::default())?)
    }

    /// How many bytes one token stands for. The tokenizer's vocabulary is byte-level, so
    /// every character of a token's spelling is one byte.
    pub fn token_bytes(&self, id: u32) -> Option<usize> {
        self.inner.id_to_token(id).map(|token| token.len())
    }
}
