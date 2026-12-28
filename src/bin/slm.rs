use slm_engine::error::{Error, Result};
use slm_engine::gguf::Gguf;
use slm_engine::hub;
use slm_engine::layers::sampler;
use slm_engine::models::Model;
use slm_engine::models::qwen35::Qwen35Caches;
use slm_engine::sampling::SamplingParams;
use slm_engine::weights::Weights;
use std::process::ExitCode;

const USAGE: &str = "usage: slm generate <model> --prompt <text> [--max-tokens <n>] [--temperature <t>] [--ignore-eos]";

struct Options {
    prompt: String,
    max_tokens: u32,
    temperature: f32,
    ignore_eos: bool,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((model, options)) = parse(&args) else {
        usage()
    };
    match generate(&model, &options) {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn parse(args: &[String]) -> Option<(String, Options)> {
    if args.first()?.as_str() != "generate" {
        return None;
    }
    let model = args.get(1)?;
    if !model.is_empty() && model.starts_with("--") {
        return None;
    }
    let mut options = Options {
        prompt: String::new(),
        max_tokens: 32,
        temperature: 0.0,
        ignore_eos: false,
    };
    let mut has_prompt = false;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                options.prompt = args.get(i + 1)?.clone();
                has_prompt = true;
                i += 2;
            }
            "--max-tokens" => {
                options.max_tokens = args.get(i + 1)?.parse().ok()?;
                i += 2;
            }
            "--temperature" => {
                options.temperature = args.get(i + 1)?.parse().ok()?;
                i += 2;
            }
            "--ignore-eos" => {
                options.ignore_eos = true;
                i += 1;
            }
            _ => return None,
        }
    }
    if !has_prompt {
        return None;
    }
    Some((model.clone(), options))
}

fn generate(model: &str, options: &Options) -> Result<String> {
    let path = hub::model_path(model)?;
    let gguf = Gguf::open(&path)?;
    let weights = Weights::open(&gguf)?;
    let model = Model::load(&gguf, &weights)?;
    let tokenizer = model.tokenizer(&gguf)?;
    let Model::Qwen35(m) = &model;

    let prompt_ids = tokenizer.encode(&options.prompt)?;
    if prompt_ids.is_empty() {
        return Err(Error::Tokenizer("the prompt encodes to no tokens".into()));
    }
    let params = SamplingParams {
        temperature: options.temperature,
        max_tokens: options.max_tokens,
        ignore_eos: options.ignore_eos,
    };

    let mut caches = Qwen35Caches::new(m.config());
    let mut generated = Vec::new();
    let mut logits = m.forward(&prompt_ids, 0, &mut caches)?;
    let mut pos = prompt_ids.len() as u32;
    loop {
        let token = sampler::sample(&logits, &params)?;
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
