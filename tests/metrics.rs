use slm_engine::config::Config;
use slm_engine::engine::AsyncLLM;
use slm_engine::engine::CacheSpec;
use slm_engine::engine::CacheStore;
use slm_engine::engine::EngineCore;
use slm_engine::engine::FinishReason;
use slm_engine::engine::ForwardContext;
use slm_engine::engine::StopReason;
use slm_engine::models::Model;
use slm_engine::models::ModelInfo;
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;
use std::time::Instant;

/// A model that echoes the token each step reads last, so a greedy request repeats its final
/// prompt token forever.
#[derive(Default)]
struct Echo {
    resume_decode: Option<Receiver<()>>,
    sampled: bool,
}

impl Model for Echo {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            name: "echo".into(),
            context_length: 1024,
            eos_token_id: 3,
            vocab_size: 4,
            step_bytes_per_token: 8,
            model_bytes: 0,
        }
    }

    fn cache_specs(&self) -> Vec<CacheSpec> {
        vec![CacheSpec::FullAttention {
            layers: 1,
            kv_heads: 1,
            head_dim: 4,
        }]
    }

    fn forward(&mut self, ctx: &ForwardContext, _: &mut CacheStore<'_>, logits: &mut [f32]) {
        if self.sampled
            && let Some(resume) = self.resume_decode.take()
        {
            resume.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        self.sampled |= !ctx.logits_indices.is_empty();
        for (row, &i) in logits
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(ctx.logits_indices)
        {
            row[ctx.tokens[i as usize] as usize] = 1.0;
        }
    }
}

fn engine() -> AsyncLLM {
    engine_with(Echo::default())
}

fn engine_with(model: Echo) -> AsyncLLM {
    AsyncLLM::new(
        Box::new(model),
        Tokenizer::test_vocab(),
        &Config {
            max_num_batched_tokens: Some(8),
            block_size: Some(4),
            memory_limit_bytes: Some(80 << 20),
            num_threads: Some(1),
            ..Config::default()
        },
    )
    .unwrap()
}

/// The value of the sample line that starts with `name{` and carries `labels`.
fn metric(text: &str, name: &str, labels: &str) -> f64 {
    text.lines()
        .find(|line| line.starts_with(&format!("{name}{{")) && line.contains(labels))
        .unwrap_or_else(|| panic!("no {name} line with {labels} in:\n{text}"))
        .rsplit(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn two_requests_sharing_a_prefix_record_the_vllm_v1_metrics() {
    let mut llm = engine();
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: 3,
        ..SamplingParams::default()
    };
    let first = llm.generate_all("abcabcabca", params.clone()).unwrap();
    assert_eq!(first.outputs[0].token_ids.len(), 3);
    assert_eq!(first.num_cached_tokens, 0);
    // Three generated tokens: every phase the request passed through has a timing.
    let timings = &first.metrics;
    assert!(timings.e2e > std::time::Duration::ZERO);
    assert!(
        timings
            .time_to_first_token
            .is_some_and(|t| t > std::time::Duration::ZERO)
    );
    assert!(
        timings
            .queue_time
            .is_some_and(|t| t > std::time::Duration::ZERO)
    );
    assert!(
        timings
            .prefill_time
            .is_some_and(|t| t > std::time::Duration::ZERO)
    );
    assert!(
        timings
            .decode_time
            .is_some_and(|t| t > std::time::Duration::ZERO)
    );
    assert!(timings.time_per_output_token.is_some());
    let second = llm
        .generate_all(
            "abcabcabca",
            SamplingParams {
                max_tokens: 2,
                ..params
            },
        )
        .unwrap();
    assert_eq!(second.outputs[0].token_ids.len(), 2);
    // The second request skipped the two full blocks it shares with the first.
    assert_eq!(second.num_cached_tokens, 8);

    let text = llm.metrics().render();
    assert!(text.contains("model_name=\"echo\""));
    // The first request read its whole prompt; the second read what the cache did not spare it.
    assert_eq!(metric(&text, "slm:prompt_tokens", ""), 12.0);
    assert_eq!(metric(&text, "slm:prompt_tokens_cached", ""), 8.0);
    assert_eq!(metric(&text, "slm:generation_tokens", ""), 5.0);
    let (queries, hits) = (
        metric(&text, "slm:prefix_cache_queries", ""),
        metric(&text, "slm:prefix_cache_hits", ""),
    );
    assert_eq!(queries, 20.0);
    assert_eq!(hits, 8.0);
    assert!(hits >= 1.0 && hits <= queries);
    // Both requests ended at their length, so they count once each under `length`.
    assert_eq!(
        metric(&text, "slm:request_success", "finished_reason=\"length\""),
        2.0
    );
    // Everything settled back to zero.
    assert_eq!(metric(&text, "slm:num_requests_running", ""), 0.0);
    assert_eq!(metric(&text, "slm:num_requests_waiting", ""), 0.0);
    assert_eq!(metric(&text, "slm:kv_cache_usage_perc", ""), 0.0);
    for name in [
        "slm:time_to_first_token_seconds",
        "slm:request_queue_time_seconds",
        "slm:request_prefill_time_seconds",
        "slm:request_decode_time_seconds",
        "slm:request_inference_time_seconds",
        "slm:e2e_request_latency_seconds",
        "slm:request_time_per_output_token_seconds",
    ] {
        assert_eq!(metric(&text, &format!("{name}_count"), ""), 2.0);
    }
    assert!(
        metric(&text, "slm:request_inference_time_seconds_sum", "") > 0.0,
        "{text}"
    );
    assert!(
        metric(&text, "slm:request_decode_time_seconds_sum", "") > 0.0,
        "{text}"
    );
    assert!(
        metric(&text, "slm:e2e_request_latency_seconds_sum", "") > 0.0,
        "{text}"
    );
}

#[test]
fn an_aborted_request_finishes_with_reason_abort() {
    // The collector can coalesce every sample before the first read.
    let (resume, paused) = channel();
    let mut llm = engine_with(Echo {
        resume_decode: Some(paused),
        ..Echo::default()
    });
    let reader = llm
        .add_request(
            "abcabcabca",
            SamplingParams {
                temperature: 0.0,
                max_tokens: 100,
                ..SamplingParams::default()
            },
        )
        .unwrap();
    assert!(!llm.get(&reader).unwrap().finished);
    llm.abort(&[reader.request_id()]);
    resume.send(()).unwrap();
    assert!(llm.get(&reader).unwrap().finished);

    // The front end answers the reader before the core books the abort, so it may take a
    // moment to appear.
    let deadline = Instant::now() + Duration::from_secs(5);
    let text = loop {
        let text = llm.metrics().render();
        if metric(&text, "slm:request_success", "finished_reason=\"abort\"") == 1.0 {
            break text;
        }
        assert!(Instant::now() < deadline, "no abort recorded in:\n{text}");
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(
        metric(&text, "slm:request_success", "finished_reason=\"stop\""),
        0.0
    );
    assert_eq!(
        metric(&text, "slm:request_success", "finished_reason=\"length\""),
        0.0
    );
}

#[test]
fn a_request_stopped_by_a_stop_string_finishes_with_reason_stop() {
    let mut llm = engine();
    let output = llm
        .generate_all(
            "ab",
            SamplingParams {
                temperature: 0.0,
                max_tokens: 10,
                stop: vec!["bb".into()],
                ..SamplingParams::default()
            },
        )
        .unwrap();
    // The echo model repeats the prompt's last token, so "bb" appears and stops the request.
    assert_eq!(output.outputs[0].finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        output.outputs[0].stop_reason,
        Some(StopReason::String("bb".into()))
    );

    // The front end answers the reader before the core books its finish, so it may take a
    // moment to appear.
    let deadline = Instant::now() + Duration::from_secs(5);
    let text = loop {
        let text = llm.metrics().render();
        if metric(&text, "slm:request_success", "finished_reason=\"stop\"") == 1.0 {
            break text;
        }
        assert!(Instant::now() < deadline, "no stop recorded in:\n{text}");
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(
        metric(&text, "slm:request_success", "finished_reason=\"abort\""),
        0.0
    );
    assert_eq!(
        metric(&text, "slm:request_success", "finished_reason=\"length\""),
        0.0
    );
}

#[test]
fn the_metrics_prefix_is_a_setting() {
    let mut llm = AsyncLLM::new(
        Box::<Echo>::default(),
        Tokenizer::test_vocab(),
        &Config {
            memory_limit_bytes: Some(80 << 20),
            metrics_prefix: Some("vllm:".into()),
            ..Config::default()
        },
    )
    .unwrap();
    llm.generate_all(
        "abcabcabca",
        SamplingParams {
            temperature: 0.0,
            max_tokens: 2,
            ..SamplingParams::default()
        },
    )
    .unwrap();
    let text = llm.metrics().render();
    assert!(text.contains("# TYPE vllm:prompt_tokens counter"), "{text}");
    assert!(!text.contains("slm:"), "{text}");
}

#[test]
fn the_logging_consumer_attaches_at_debug_level_only() {
    let debug = Config {
        memory_limit_bytes: Some(80 << 20),
        log_level: Some(log::LevelFilter::Debug),
        ..Config::default()
    }
    .resolve(&Echo::default())
    .unwrap();
    let core = EngineCore::new(Box::<Echo>::default(), debug).unwrap();
    assert_eq!(core.num_stat_loggers(), 2);

    let default = Config {
        memory_limit_bytes: Some(80 << 20),
        ..Config::default()
    }
    .resolve(&Echo::default())
    .unwrap();
    let core = EngineCore::new(Box::<Echo>::default(), default).unwrap();
    assert_eq!(core.num_stat_loggers(), 1);
}

#[test]
fn default_engines_log_nothing() {
    // The debug step line is gated on the engine's own level, which no default reaches.
    let config = Config {
        memory_limit_bytes: Some(80 << 20),
        ..Config::default()
    }
    .resolve(&Echo::default())
    .unwrap();
    assert!(config.log_level < log::LevelFilter::Debug);
}
