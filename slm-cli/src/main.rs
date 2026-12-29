use clap::{Parser, Subcommand};
use slm_engine::error::Result;
use slm_engine::gguf::Gguf;
use slm_engine::hub;
use slm_engine::layers::sampler;
use slm_engine::models::Model;
use slm_engine::models::qwen35::Qwen35Caches;
use slm_engine::sampling::SamplingParams;
use slm_engine::weights::Weights;
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "slm", version, about = "Command-line tool for slm-engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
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
        /// Generates past the end-of-text token
        #[arg(long)]
        ignore_eos: bool,
    },
}

fn main() -> ExitCode {
    let Command::Generate {
        model,
        prompt,
        max_tokens,
        temperature,
        ignore_eos,
    } = Cli::parse().command;
    let params = SamplingParams {
        temperature,
        max_tokens,
        ignore_eos,
    };
    match generate(&model, &prompt, &params) {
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

fn generate(model: &str, prompt: &str, params: &SamplingParams) -> Result<String> {
    let path = hub::model_path(model)?;
    let gguf = Gguf::open(&path)?;
    let weights = Weights::from_gguf(&gguf)?;
    let model = Model::from_gguf(&gguf, &weights)?;
    let tokenizer = model.tokenizer(&gguf)?;
    // The header holds the tokenizer strings (32 MiB) and nothing reads it past this point.
    drop(gguf);
    let Model::Qwen35(m) = &model;

    let prompt_ids = tokenizer.encode(prompt)?;
    if prompt_ids.is_empty() {
        return Err(slm_engine::Error::Tokenizer(
            "the prompt encodes to no tokens".into(),
        ));
    }
    let mut caches = Qwen35Caches::new(m.config());
    let mut generated = Vec::new();
    let mut logits = m.forward(&prompt_ids, 0, &mut caches)?;
    let mut pos = prompt_ids.len() as u32;
    loop {
        let token = sampler::sample(&logits, params)?;
        if !params.ignore_eos && token == m.config().eos_token_id {
            break;
        }
        generated.push(token);
        if generated.len() as u32 == params.max_tokens {
            break;
        }
        logits = m.forward(std::slice::from_ref(&token), pos, &mut caches)?;
        pos += 1;
    }
    tokenizer.decode(&generated)
}
