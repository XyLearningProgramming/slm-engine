use crate::error::Error;
use crate::error::Result;
use crate::gguf::Gguf;
use std::borrow::Cow;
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
    // Decoding individual tokens to String loses incomplete UTF-8 sequences.
    bytes: Vec<u8>,
    offsets: Vec<u32>,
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
        Self::from_parts(pattern, &tokens, &token_types, &merges)
    }

    /// A three-token vocabulary (`a`, `b`, `c`) for tests that need a tokenizer without a
    /// model file.
    #[doc(hidden)]
    pub fn test_vocab() -> Self {
        Self::from_parts(SPLIT_RULES[0].1, &["a", "b", "c"], &[NORMAL; 3], &[]).unwrap()
    }

    fn from_parts(
        pattern: &str,
        tokens: &[&str],
        token_types: &[i32],
        merges: &[&str],
    ) -> Result<Self> {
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
        let mut bytes = Vec::new();
        let mut offsets = vec![0];
        for token in &tokens[..vocab_size] {
            for c in token.chars() {
                // Inverse of GPT-2 bytes_to_unicode for non-printing bytes.
                bytes.push(match c as u32 {
                    b @ (33..=126 | 161..=172 | 174..=255) => b as u8,
                    b @ 256..=288 => (b - 256) as u8,
                    b @ 289..=322 => (b - 289 + 127) as u8,
                    323 => 173,
                    _ => {
                        return Err(Error::Tokenizer(format!(
                            "invalid byte-level token {token}"
                        )));
                    }
                });
            }
            offsets.push(
                u32::try_from(bytes.len())
                    .map_err(|_| Error::Tokenizer("byte vocabulary too large".into()))?,
            );
        }
        Ok(Self {
            inner,
            bytes,
            offsets,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut encodings = self.inner.encode(text, &EncodeOptions::default()).wait()?;
        Ok(encodings.remove(0).ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(self.inner.decode(ids, &DecodeOptions::default())?)
    }

    pub(crate) fn decode_token(&self, id: u32) -> Result<Cow<'_, [u8]>> {
        let id = id as usize;
        if id < self.offsets.len() - 1 {
            let start = self.offsets[id] as usize;
            let end = self.offsets[id + 1] as usize;
            return Ok(Cow::Borrowed(&self.bytes[start..end]));
        }
        // Use the decoder's usual handling of added and special tokens.
        Ok(Cow::Owned(self.decode(&[id as u32])?.into_bytes()))
    }

    /// How many bytes the token contributes before UTF-8 decoding.
    pub fn token_bytes(&self, id: u32) -> Option<usize> {
        self.inner.id_to_token(id)?;
        self.decode_token(id).ok().map(|bytes| bytes.len())
    }
}
