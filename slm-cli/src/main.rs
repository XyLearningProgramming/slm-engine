use clap::Parser;
use clap::Subcommand;
use slm_engine::LevelFilter;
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
    /// Generates text from a prompt
    Generate {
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
        /// Generates past the end-of-text token
        #[arg(long)]
        ignore_eos: bool,
    },
}

fn main() -> ExitCode {
    let Cli { command, log_level } = Cli::parse();
    logging::init(log_level);
    let Command::Generate {
        model,
        prompt,
        max_tokens,
        temperature,
        ignore_eos,
        kv_cache_dtype,
    } = command;
    let params = SamplingParams {
        temperature,
        max_tokens,
        ignore_eos,
        ..SamplingParams::default()
    };
    match generate(&model, &prompt, &params, log_level, kv_cache_dtype) {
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

fn generate(
    model: &str,
    prompt: &str,
    params: &SamplingParams,
    log_level: LevelFilter,
    kv_cache_dtype: Option<CacheFormat>,
) -> Result<String> {
    let path = hub::model_path(model)?;
    let gguf = Gguf::open(&path)?;
    let weights = Weights::from_gguf(&gguf)?;
    let model = models::from_config(models::ModelConfig::from_gguf(&gguf)?, &weights)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    // The header holds the tokenizer strings (32 MiB) and nothing reads it past this point.
    drop(gguf);
    let config = Config {
        memory_limit_bytes: cgroup_memory_limit().or(Some(MEMORY_LIMIT_BYTES)),
        log_level: Some(log_level),
        kv_cache_dtype,
        ..Config::default()
    };
    let mut engine = AsyncLLM::new(model, tokenizer, &config)?;
    let mut text = String::new();
    for output in engine.generate(prompt, params.clone())? {
        text = output?.outputs.remove(0).text;
    }
    Ok(text)
}
