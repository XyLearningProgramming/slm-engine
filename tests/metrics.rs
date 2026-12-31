use slm_engine::config::Config;
use slm_engine::engine::AsyncLLM;
use slm_engine::engine::CacheSpec;
use slm_engine::engine::CacheStore;
use slm_engine::engine::FinishReason;
use slm_engine::engine::ForwardContext;
use slm_engine::engine::StopReason;
use slm_engine::models::Model;
use slm_engine::models::ModelInfo;
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;
use std::time::Duration;
use std::time::Instant;

/// A model that echoes the token each step reads last, so a greedy request repeats its final
/// prompt token forever.
struct Echo;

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
    AsyncLLM::new(
        Box::new(Echo),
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
    assert_eq!(metric(&text, "vllm:prompt_tokens", ""), 12.0);
    assert_eq!(metric(&text, "vllm:prompt_tokens_cached", ""), 8.0);
    assert_eq!(metric(&text, "vllm:generation_tokens", ""), 5.0);
    let (queries, hits) = (
        metric(&text, "vllm:prefix_cache_queries", ""),
        metric(&text, "vllm:prefix_cache_hits", ""),
    );
    assert_eq!(queries, 20.0);
    assert_eq!(hits, 8.0);
    assert!(hits >= 1.0 && hits <= queries);
    // Both requests ended at their length, so they count once each under `length`.
    assert_eq!(
        metric(&text, "vllm:request_success", "finished_reason=\"length\""),
        2.0
    );
    // Everything settled back to zero.
    assert_eq!(metric(&text, "vllm:num_requests_running", ""), 0.0);
    assert_eq!(metric(&text, "vllm:num_requests_waiting", ""), 0.0);
    assert_eq!(metric(&text, "vllm:kv_cache_usage_perc", ""), 0.0);
    for name in [
        "vllm:time_to_first_token_seconds",
        "vllm:request_queue_time_seconds",
        "vllm:request_prefill_time_seconds",
        "vllm:request_decode_time_seconds",
        "vllm:request_inference_time_seconds",
        "vllm:e2e_request_latency_seconds",
        "vllm:request_time_per_output_token_seconds",
    ] {
        assert_eq!(metric(&text, &format!("{name}_count"), ""), 2.0);
    }
    assert!(
        metric(&text, "vllm:request_inference_time_seconds_sum", "") > 0.0,
        "{text}"
    );
    assert!(
        metric(&text, "vllm:request_decode_time_seconds_sum", "") > 0.0,
        "{text}"
    );
    assert!(
        metric(&text, "vllm:e2e_request_latency_seconds_sum", "") > 0.0,
        "{text}"
    );
}

#[test]
fn an_aborted_request_finishes_with_reason_abort() {
    let mut llm = engine();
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
    assert!(llm.get(&reader).unwrap().finished);

    // The front end answers the reader before the core books the abort, so it may take a
    // moment to appear.
    let deadline = Instant::now() + Duration::from_secs(5);
    let text = loop {
        let text = llm.metrics().render();
        if metric(&text, "vllm:request_success", "finished_reason=\"abort\"") == 1.0 {
            break text;
        }
        assert!(Instant::now() < deadline, "no abort recorded in:\n{text}");
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(
        metric(&text, "vllm:request_success", "finished_reason=\"stop\""),
        0.0
    );
    assert_eq!(
        metric(&text, "vllm:request_success", "finished_reason=\"length\""),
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
        if metric(&text, "vllm:request_success", "finished_reason=\"stop\"") == 1.0 {
            break text;
        }
        assert!(Instant::now() < deadline, "no stop recorded in:\n{text}");
        std::thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(
        metric(&text, "vllm:request_success", "finished_reason=\"abort\""),
        0.0
    );
    assert_eq!(
        metric(&text, "vllm:request_success", "finished_reason=\"length\""),
        0.0
    );
}

#[test]
fn default_engines_log_nothing() {
    // The debug step line is gated on the engine's own level, which no default reaches.
    let config = Config {
        memory_limit_bytes: Some(80 << 20),
        ..Config::default()
    }
    .resolve(&Echo)
    .unwrap();
    assert!(config.log_level < log::LevelFilter::Debug);
}
