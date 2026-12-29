use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Gguf(String),
    Tokenizer(String),
    Hub(String),
    Cache(String),
    Config(String),
    ModelConfig(String),
    Sampling(String),
    Engine(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io: {e}"),
            Self::Gguf(e) => write!(f, "gguf: {e}"),
            Self::Tokenizer(e) => write!(f, "tokenizer: {e}"),
            Self::Hub(e) => write!(f, "hub: {e}"),
            Self::Cache(e) => write!(f, "cache: {e}"),
            Self::Config(e) => write!(f, "config: {e}"),
            Self::ModelConfig(e) => write!(f, "model config: {e}"),
            Self::Sampling(e) => write!(f, "sampling: {e}"),
            Self::Engine(e) => write!(f, "engine: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<tokenizers::Error> for Error {
    fn from(e: tokenizers::Error) -> Self {
        Self::Tokenizer(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
