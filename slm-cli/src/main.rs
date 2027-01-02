use clap::Args;
use clap::Parser;
use clap::Subcommand;
use minijinja::syntax::SyntaxConfig;
use minijinja::{Environment, ErrorKind, Value, context};
use slm_engine::LevelFilter;
use slm_engine::config::Config;
use slm_engine::config::cgroup_memory_limit;
use slm_engine::engine::AsyncLLM;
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

fn chat_prompt(
    template: &str,
    system: Option<&str>,
    user: &str,
    enable_thinking: Option<bool>,
) -> Result<String, minijinja::Error> {
    if template.trim().is_empty() {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "empty tokenizer.chat_template",
        ));
    }
    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(context! { role => "system", content => system });
    }
    messages.push(context! { role => "user", content => user });

    let mut env = Environment::new();
    env.set_syntax(
        SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()?,
    );
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |message: String| -> Result<(), minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
        },
    );
    env.set_fuel(Some(500_000));
    env.render_str(
        template,
        context! {
            messages => messages,
            add_generation_prompt => true,
            enable_thinking => enable_thinking.map_or(Value::UNDEFINED, Value::from),
        },
    )
}

fn generate(
    command: Command,
    log_level: LevelFilter,
) -> Result<String, Box<dyn std::error::Error>> {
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
        chat_prompt(
            gguf.string("tokenizer.chat_template")?,
            system.as_deref(),
            &generation.prompt,
            enable_thinking,
        )?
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
    fn chat_passes_messages_as_data_and_uses_the_template_default() {
        let template = "{% for m in messages %}{{ m.role }}={{ m.content.strip() }}|{% endfor %}{% if add_generation_prompt %}{{ enable_thinking|default('auto') }}{% endif %}";
        assert_eq!(
            chat_prompt(template, Some(" rules "), " {{ 2 + 2 }} ", None).unwrap(),
            "system=rules|user={{ 2 + 2 }}|auto"
        );
        assert_eq!(
            chat_prompt(template, None, "hi", Some(false)).unwrap(),
            "user=hi|False"
        );
        for invalid in [" ", "{% bad %}", "{{ raise_exception('bad role') }}"] {
            assert!(chat_prompt(invalid, None, "hi", None).is_err());
        }
    }

    #[test]
    fn qwen35_uses_the_gguf_thinking_markers() {
        let path = hub::model_path(models::qwen35::MODEL_QWEN3_5_0_8B).unwrap();
        let gguf = Gguf::open(path).unwrap();
        let template = gguf.string("tokenizer.chat_template").unwrap();
        let render = |thinking| chat_prompt(template, None, " What is 2+2? ", thinking).unwrap();
        let first = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n";
        assert_eq!(render(Some(true)), first);
        assert_eq!(render(Some(false)), format!("{first}\n</think>\n\n"));
        assert_eq!(render(None), render(Some(false)));
    }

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
