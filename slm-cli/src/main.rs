use clap::Args;
use clap::Parser;
use clap::Subcommand;
use serde_json::json;
use slm_engine::LevelFilter;
use slm_engine::chat::{ChatOptions, ChatTemplate};
use slm_engine::config::Config;
use slm_engine::config::cgroup_memory_limit;
use slm_engine::engine::AsyncLLM;
use slm_engine::error::Result;
use slm_engine::gguf::Gguf;
use slm_engine::hub;
use slm_engine::kernels::CacheFormat;
use slm_engine::logging;
use slm_engine::models;
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;
use slm_engine::weights::Weights;
use std::process::ExitCode;

/// The memory limit of the production pod, which this tool assumes when no cgroup sets one.
const MEMORY_LIMIT_BYTES: u64 = 1 << 30;

#[derive(Parser)]
#[command(name = "slm", version, about = "Command-line tool for slm-engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
    /// The level the engine logs at
    #[arg(long, global = true, default_value = "warn")]
    log_level: LevelFilter,
}

#[derive(Subcommand)]
enum Command {
    /// Complete a raw prompt, including any caller-supplied formatting
    Generate(Generation),
    /// Format a user message with the model's GGUF chat template and reply
    Chat {
        #[command(flatten)]
        generation: Generation,
        /// Optional system message before the user message
        #[arg(long)]
        system: Option<String>,
        /// Override the template's thinking mode
        #[arg(long, num_args = 0..=1, default_missing_value = "true")]
        enable_thinking: Option<bool>,
    },
}

#[derive(Args)]
struct Generation {
    /// Local GGUF path or `owner/repo@commit:file.gguf` on Hugging Face
    model: String,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value_t = 32)]
    max_tokens: u32,
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    /// Attention cache format. Defaults to q4 for supported head widths.
    #[arg(long, value_name = "q4|f16")]
    kv_cache_dtype: Option<CacheFormat>,
    /// Generate past the end-of-text token
    #[arg(long)]
    ignore_eos: bool,
}

fn main() -> ExitCode {
    let Cli { command, log_level } = Cli::parse();
    logging::init(log_level);
    match generate(command, log_level) {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("slm: {e}");
            ExitCode::FAILURE
        }
    }
}

fn generate(command: Command, log_level: LevelFilter) -> Result<String> {
    let (generation, chat) = match command {
        Command::Generate(generation) => (generation, None),
        Command::Chat {
            generation,
            system,
            enable_thinking,
        } => (generation, Some((system, enable_thinking))),
    };
    let path = hub::model_path(&generation.model)?;
    let gguf = Gguf::open(&path)?;
    let prompt = if let Some((system, enable_thinking)) = chat {
        let mut messages = Vec::new();
        if let Some(system) = system {
            messages.push(json!({"role": "system", "content": system}));
        }
        messages.push(json!({"role": "user", "content": generation.prompt}));
        let options = ChatOptions {
            enable_thinking,
            ..ChatOptions::default()
        };
        ChatTemplate::from_gguf(&gguf)?.render(&messages, options)?
    } else {
        generation.prompt
    };
    let weights = Weights::from_gguf(&gguf)?;
    let model = models::from_config(models::ModelConfig::from_gguf(&gguf)?, &weights)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    // The header holds the tokenizer strings (32 MiB) and nothing reads it past this point.
    drop(gguf);
    let config = Config {
        memory_limit_bytes: cgroup_memory_limit().or(Some(MEMORY_LIMIT_BYTES)),
        log_level: Some(log_level),
        kv_cache_dtype: generation.kv_cache_dtype,
        ..Config::default()
    };
    let mut engine = AsyncLLM::new(model, tokenizer, &config)?;
    let params = SamplingParams {
        temperature: generation.temperature,
        max_tokens: generation.max_tokens,
        ignore_eos: generation.ignore_eos,
        ..SamplingParams::default()
    };
    let mut text = String::new();
    for output in engine.generate(&prompt, params)? {
        text = output?.outputs.remove(0).text;
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_is_only_a_chat_option_and_is_unset_by_default() {
        for (flags, expected) in [
            (vec![], None),
            (vec!["--enable-thinking"], Some(true)),
            (vec!["--enable-thinking", "false"], Some(false)),
        ] {
            let cli = Cli::try_parse_from(
                ["slm", "chat", "model", "--prompt", "hi"]
                    .into_iter()
                    .chain(flags),
            )
            .unwrap();
            let Command::Chat {
                enable_thinking, ..
            } = cli.command
            else {
                unreachable!()
            };
            assert_eq!(enable_thinking, expected);
        }
        assert!(
            Cli::try_parse_from([
                "slm",
                "generate",
                "model",
                "--prompt",
                "hi",
                "--enable-thinking"
            ])
            .is_err()
        );
    }
}
