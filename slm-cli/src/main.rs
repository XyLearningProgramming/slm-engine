use clap::{Parser, Subcommand};
use slm_engine::config::Config;
use slm_engine::engine::ModelRunner;
use slm_engine::error::Result;
use slm_engine::gguf::Gguf;
use slm_engine::hub;
use slm_engine::layers::sampler;
use slm_engine::models;
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;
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
    let model = models::from_gguf(&gguf, &weights)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    // The header holds the tokenizer strings (32 MiB) and nothing reads it past this point.
    drop(gguf);
    let config = Config::default();
    let mut runner = ModelRunner::new(model, &config)?;
    let info = runner.info();

    let prompt_ids = tokenizer.encode(prompt)?;
    if prompt_ids.is_empty() {
        return Err(slm_engine::Error::Tokenizer(
            "the prompt encodes to no tokens".into(),
        ));
    }
    let mut sequence = runner.add(prompt_ids)?;
    let mut remaining = sequence.tokens();
    let mut row = None;
    while remaining > 0 {
        let count = remaining.min(config.max_num_batched_tokens);
        let done = runner.forward(std::slice::from_mut(&mut sequence), &[count])?;
        if let Some(&(_, logits_row)) = done.first() {
            row = Some(logits_row);
        }
        remaining -= count;
    }
    let mut logits = runner.logits(row.expect("the last prompt token gets logits"));

    let mut generated = Vec::new();
    loop {
        let token = sampler::sample(logits, params)?;
        if !params.ignore_eos && token == info.eos_token_id {
            break;
        }
        generated.push(token);
        if generated.len() as u32 == params.max_tokens {
            break;
        }
        sequence.push(token);
        let done = runner.forward(std::slice::from_mut(&mut sequence), &[1])?;
        logits = runner.logits(done[0].1);
    }
    tokenizer.decode(&generated)
}
