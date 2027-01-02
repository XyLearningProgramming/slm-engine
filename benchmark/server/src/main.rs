//! The benchmark's HTTP face for slm-engine. The library stays serverless; this adapter wraps `AsyncLLM` behind the
//! same streaming `/v1/chat/completions` that llama.cpp and vLLM serve, plus `/health` and `/metrics`, so the
//! harness measures the engine under the pod's limits like the other servers.
//!
//! The adapter uses the model's GGUF chat template. Its `slm_bench_*` counters track the
//! prompt and output tokens observed at the serving boundary.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use minijinja::syntax::SyntaxConfig;
use minijinja::value::Serde;
use minijinja::{Environment, ErrorKind, Value, context};
use serde::{Deserialize, Serialize};
use serde_json::json;
use slm_engine::config::{Config, cgroup_memory_limit};
use slm_engine::engine::AsyncLLM;
use slm_engine::gguf::Gguf;
use slm_engine::hub;
use slm_engine::kernels::{self, CacheFormat, Isa};
use slm_engine::models;
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;
use slm_engine::weights::Weights;
use tokio_stream::wrappers::UnboundedReceiverStream;

#[derive(Parser)]
struct Args {
    /// A local GGUF path or `owner/repo@commit:file.gguf`.
    #[arg(long)]
    model: String,
    #[arg(long, default_value_t = 0)]
    port: u16,
    #[arg(long)]
    threads: Option<usize>,
    #[arg(long)]
    max_model_len: Option<u32>,
    #[arg(long, default_value_t = 4)]
    max_num_seqs: usize,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    prefix_caching: bool,
    /// KV storage is independent of GGUF weight quantization.
    #[arg(long, value_name = "q4|f16")]
    kv_cache_dtype: Option<CacheFormat>,
    /// Expected runtime kernels. Refuse to record a run under the wrong label.
    #[arg(long)]
    kernels: Option<String>,
}

impl Args {
    fn engine_config(&self, cgroup_limit: Option<u64>) -> Config {
        Config {
            memory_limit_bytes: cgroup_limit.or(Some(1 << 30)),
            num_threads: self.threads,
            kv_cache_dtype: self.kv_cache_dtype,
            max_model_len: self.max_model_len,
            max_num_seqs: Some(self.max_num_seqs),
            enable_prefix_caching: Some(self.prefix_caching),
            ..Config::default()
        }
    }
}

#[derive(Default)]
struct Counters {
    requests: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    output_tokens: AtomicU64,
}

struct App {
    template: Environment<'static>,
    engine: Mutex<AsyncLLM>,
    counters: Counters,
    memory: slm_engine::engine::MemoryUsage,
    kernels: &'static str,
}

#[derive(Deserialize, Serialize)]
struct Message {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatTemplateKwargs {
    enable_thinking: Option<bool>,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Message>,
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    temperature: f32,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: StreamOptions,
}

const TEMPLATE: &str = "tokenizer.chat_template";

fn chat_template(gguf: &Gguf) -> Result<Environment<'static>, Box<dyn std::error::Error>> {
    let source = gguf.string(TEMPLATE)?;
    if source.trim().is_empty() {
        return Err("empty tokenizer.chat_template".into());
    }
    // Qwen uses Jinja whitespace trimming, Python string methods and raise_exception.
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
    env.add_template_owned(TEMPLATE, source.to_owned())?;
    Ok(env)
}

impl ChatRequest {
    fn prompt(&self, env: &Environment<'_>) -> Result<String, minijinja::Error> {
        if self.messages.is_empty() {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "chat requires at least one message",
            ));
        }
        let thinking = self
            .chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.enable_thinking);
        env.get_template(TEMPLATE)?.render(context! {
            messages => Serde(&self.messages),
            add_generation_prompt => true,
            enable_thinking => thinking.map_or(Value::UNDEFINED, Value::from),
        })
    }
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

fn default_max_tokens() -> u32 {
    16
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let kernels = match kernels::isa() {
        Isa::Scalar => "scalar",
        Isa::Avx2 => "avx2",
    };
    if let Some(expected) = &args.kernels
        && expected != kernels
    {
        return Err(format!("expected {expected} kernels, detected {kernels}").into());
    }
    let path = hub::model_path(&args.model)?;
    let gguf = Gguf::open(&path)?;
    let template = chat_template(&gguf)?;
    let weights = Weights::from_gguf(&gguf)?;
    let model = models::from_config(models::ModelConfig::from_gguf(&gguf)?, &weights)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    drop(gguf);
    let config = args.engine_config(cgroup_memory_limit());
    let engine = AsyncLLM::new(model, tokenizer, &config)?;
    let resolved = engine.config();
    let memory = engine.memory();
    eprintln!(
        "slm-bench-server: kernels {kernels}, KV {:?}",
        resolved.cache.kv_cache_dtype
    );
    eprintln!(
        "slm-bench-server: weights {:.0} MiB, cache pool {:.0} MiB ({} blocks of {} B), step buffers {:.0} MiB; max_model_len {}, max_num_seqs {}, step budget {} tokens, {} threads",
        memory.model_bytes as f64 / 1048576.0,
        memory.cache_bytes as f64 / 1048576.0,
        resolved.cache.num_blocks,
        resolved.cache.bytes_per_block,
        memory.step_bytes as f64 / 1048576.0,
        resolved.scheduler.max_model_len,
        resolved.scheduler.max_num_seqs,
        resolved.scheduler.max_num_batched_tokens,
        resolved.num_threads
    );
    let app = Arc::new(App {
        template,
        engine: Mutex::new(engine),
        counters: Counters::default(),
        memory,
        kernels,
    });
    let router = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models_list))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", args.port)).await?;
    axum::serve(listener, router).await?;
    Ok(())
}

async fn health() -> impl IntoResponse {
    StatusCode::OK
}

async fn models_list() -> impl IntoResponse {
    Json(json!({"object": "list", "data": [{"id": "bench", "object": "model"}]}))
}

async fn metrics(State(app): State<Arc<App>>) -> impl IntoResponse {
    let c = &app.counters;
    let m = &app.memory;
    format!(
        "# HELP slm_bench_requests_total Requests the adapter admitted.\n# TYPE slm_bench_requests_total counter\nslm_bench_requests_total {}\n# HELP slm_bench_prompt_tokens_total Prompt tokens of admitted requests.\n# TYPE slm_bench_prompt_tokens_total counter\nslm_bench_prompt_tokens_total {}\n# HELP slm_bench_cached_tokens_total Prompt tokens a prefix cache hit spared.\n# TYPE slm_bench_cached_tokens_total counter\nslm_bench_cached_tokens_total {}\n# HELP slm_bench_output_tokens_total Tokens generated.\n# TYPE slm_bench_output_tokens_total counter\nslm_bench_output_tokens_total {}\n# HELP slm_bench_model_bytes Model weights as the engine accounts them.\n# TYPE slm_bench_model_bytes gauge\nslm_bench_model_bytes {}\n# HELP slm_bench_cache_bytes Cache pool as the engine accounts it.\n# TYPE slm_bench_cache_bytes gauge\nslm_bench_cache_bytes {}\n# HELP slm_bench_step_bytes Step buffers as the engine accounts them.\n# TYPE slm_bench_step_bytes gauge\nslm_bench_step_bytes {}\n# HELP slm_bench_kernels_info The kernel implementation selected at runtime.\n# TYPE slm_bench_kernels_info gauge\nslm_bench_kernels_info{{name=\"{}\"}} 1\n",
        c.requests.load(Ordering::Relaxed),
        c.prompt_tokens.load(Ordering::Relaxed),
        c.cached_tokens.load(Ordering::Relaxed),
        c.output_tokens.load(Ordering::Relaxed),
        m.model_bytes,
        m.cache_bytes,
        m.step_bytes,
        app.kernels
    )
}

async fn chat(State(app): State<Arc<App>>, Json(request): Json<ChatRequest>) -> Response {
    let prompt = match request.prompt(&app.template) {
        Ok(prompt) => prompt,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let params = SamplingParams {
        temperature: request.temperature,
        max_tokens: request.max_tokens,
        ignore_eos: request.ignore_eos,
        ..SamplingParams::default()
    };
    let collector = {
        let mut engine = app.engine.lock().unwrap();
        match engine.add_request(&prompt, params) {
            Ok(collector) => collector,
            Err(e) => return error_response(StatusCode::BAD_REQUEST, &e.to_string()),
        }
    };
    app.counters.requests.fetch_add(1, Ordering::Relaxed);
    let app = app.clone();
    if request.stream {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut sent_text = 0usize;
            let mut prompt_tokens = None;
            let mut cached = 0usize;
            loop {
                match collector.try_get_nowait() {
                    Ok(Some(output)) => {
                        if prompt_tokens.is_none() {
                            prompt_tokens = Some(output.prompt_token_ids.len());
                            cached = output.num_cached_tokens;
                        }
                        let completion = &output.outputs[0];
                        if completion.text.len() > sent_text {
                            let piece = &completion.text[sent_text..];
                            sent_text = completion.text.len();
                            let _ = tx.send(Ok(Event::default().data(chunk_json(piece, false))));
                        }
                        if output.finished {
                            let sent_tokens = completion.token_ids.len();
                            if let Some(p) = prompt_tokens {
                                app.counters
                                    .prompt_tokens
                                    .fetch_add(p as u64, Ordering::Relaxed);
                                app.counters
                                    .cached_tokens
                                    .fetch_add(cached as u64, Ordering::Relaxed);
                            }
                            app.counters
                                .output_tokens
                                .fetch_add(sent_tokens as u64, Ordering::Relaxed);
                            if request.stream_options.include_usage {
                                let _ = tx.send(Ok(Event::default().data(usage_json(
                                    prompt_tokens,
                                    sent_tokens,
                                    cached,
                                ))));
                            }
                            let _ = tx.send(Ok(Event::default().data("[DONE]")));
                            break;
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        let _ = tx.send(Ok(
                            Event::default().data(json!({"error": e.to_string()}).to_string())
                        ));
                        break;
                    }
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        });
        Sse::new(UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let output = loop {
            match collector.try_get_nowait() {
                Ok(Some(output)) if output.finished => break output,
                Ok(_) => {}
                Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        };
        let completion = &output.outputs[0];
        let n_out = completion.token_ids.len();
        app.counters
            .prompt_tokens
            .fetch_add(output.prompt_token_ids.len() as u64, Ordering::Relaxed);
        app.counters
            .cached_tokens
            .fetch_add(output.num_cached_tokens as u64, Ordering::Relaxed);
        app.counters
            .output_tokens
            .fetch_add(n_out as u64, Ordering::Relaxed);
        Json(json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": completion.text}, "finish_reason": finish(completion)}],
            "usage": {"prompt_tokens": output.prompt_token_ids.len(), "completion_tokens": n_out, "total_tokens": output.prompt_token_ids.len() + n_out},
        }))
        .into_response()
    }
}

fn finish(completion: &slm_engine::engine::CompletionOutput) -> &'static str {
    match completion.finish_reason {
        Some(slm_engine::engine::FinishReason::Stop) => "stop",
        _ => "length",
    }
}

fn chunk_json(piece: &str, _: bool) -> String {
    json!({"choices": [{"index": 0, "delta": {"role": "assistant", "content": piece}}]}).to_string()
}

fn usage_json(prompt_tokens: Option<usize>, completion_tokens: usize, cached: usize) -> String {
    json!({"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens.map(|p| p + completion_tokens), "prompt_tokens_details": {"cached_tokens": cached}}}).to_string()
}

fn error_response(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": "invalid_request_error"}})),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Captured with llama.cpp b13880 /apply-template and /tokenize on the pinned GGUF.
    #[test]
    fn chat_prompts_and_token_ids_match_llama_cpp() {
        let path = hub::model_path(models::qwen35::MODEL_QWEN3_5_0_8B).unwrap();
        let gguf = Gguf::open(path).unwrap();
        let env = chat_template(&gguf).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        drop(gguf);
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../tests/fixtures/chat_qwen35.json")).unwrap();
        for case in cases {
            let mut request: ChatRequest = serde_json::from_value(json!({
                "messages": case["messages"],
                "chat_template_kwargs": {"enable_thinking":case["enable_thinking"]},
            }))
            .unwrap();
            let prompt = request.prompt(&env).unwrap();
            assert_eq!(prompt, case["prompt"]);
            assert_eq!(json!(tokenizer.encode(&prompt).unwrap()), case["tokens"]);
            if case["enable_thinking"] == false {
                request.chat_template_kwargs = None;
                assert_eq!(request.prompt(&env).unwrap(), prompt);
            }
        }
        for messages in [
            json!([]),
            json!([{"role":"user","content":"hi"},{"role":"system","content":"late"}]),
        ] {
            let request: ChatRequest =
                serde_json::from_value(json!({"messages":messages})).unwrap();
            assert!(request.prompt(&env).is_err());
        }
    }

    #[test]
    fn chat_settings_only_accept_the_supported_thinking_option() {
        let body = json!({"messages": [{"role": "user", "content": "hello"}]});
        let request: ChatRequest = serde_json::from_value(body.clone()).unwrap();
        assert!(request.chat_template_kwargs.is_none());
        assert_eq!(
            serde_json::to_value(request.messages).unwrap(),
            body["messages"]
        );
        for thinking in [false, true] {
            let mut body = body.clone();
            body["chat_template_kwargs"] = json!({"enable_thinking":thinking});
            let request: ChatRequest = serde_json::from_value(body).unwrap();
            assert_eq!(
                request.chat_template_kwargs.unwrap().enable_thinking,
                Some(thinking)
            );
        }
        let mut bad = body;
        bad["chat_template_kwargs"] = json!({"enable_thinking": "false"});
        assert!(serde_json::from_value::<ChatRequest>(bad).is_err());
    }

    #[test]
    fn one_gib_is_only_a_fallback_outside_a_limited_cgroup() {
        let args = Args::try_parse_from(["bench", "--model", "model.gguf"]).unwrap();
        for limit in [896 << 20, 2 << 30] {
            assert_eq!(
                args.engine_config(Some(limit)).memory_limit_bytes,
                Some(limit)
            );
        }
        assert_eq!(args.engine_config(None).memory_limit_bytes, Some(1 << 30));
    }

    #[test]
    fn cache_format_is_independent_of_model_quantization() {
        let parse = |extra: &[&str]| {
            Args::try_parse_from(
                ["bench", "--model", "Q4_K_M.gguf"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
        };
        assert_eq!(parse(&[]).unwrap().engine_config(None).kv_cache_dtype, None);
        assert_eq!(
            parse(&["--kv-cache-dtype", "f16"]).unwrap().kv_cache_dtype,
            Some(CacheFormat::F16)
        );
        assert_eq!(
            parse(&["--kv-cache-dtype", "q4"]).unwrap().kv_cache_dtype,
            Some(CacheFormat::Q4)
        );
        assert!(parse(&["--kv-cache-dtype", "q8_0"]).is_err());
    }
}
