use serde_json::Value;
use slm_engine::config::Config;
use slm_engine::engine::{Engine, FinishReason, RequestOutput};
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::models::{self, qwen35};
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;
use slm_engine::weights::Weights;

fn prompts() -> (String, String) {
    let fixture: Value = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/generation_qwen35.json")
            .expect("tests/fixtures/generation_qwen35.json is missing"),
    )
    .unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    (
        cases[0]["prompt"].as_str().unwrap().to_string(),
        cases[1]["prompt"].as_str().unwrap().to_string(),
    )
}

fn config(max_num_batched_tokens: Option<usize>) -> Config {
    Config {
        memory_limit_bytes: Some(1 << 30),
        max_num_batched_tokens,
        ..Config::default()
    }
}

fn greedy(max_tokens: u32) -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        max_tokens,
        ..SamplingParams::default()
    }
}

/// Runs requests to the end and returns each request's generated tokens by request id.
fn run_to_the_end(engine: &mut Engine<'_>) -> Vec<(u64, Vec<u32>)> {
    let mut finished = Vec::new();
    for _ in 0..40 {
        for output in engine.step().unwrap() {
            if output.finish_reason.is_some() {
                finished.push((output.request_id, output.token_ids));
            }
        }
        if engine.config().scheduler.max_num_seqs > 0 && finished.len() == 2 {
            return finished;
        }
    }
    finished
}

#[test]
fn two_requests_share_steps_and_generate_what_each_generates_alone() {
    let (first, second) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();

    let mut alone = Vec::new();
    for prompt in [&first, &second] {
        let model = models::from_gguf(&gguf, &weights).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let mut engine = Engine::new(model, tokenizer, &config(None)).unwrap();
        let request_id = engine.add_request(prompt, greedy(4)).unwrap();
        let finished = run_to_the_end(&mut engine);
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].0, request_id);
        alone.push(finished[0].1.clone());
    }

    let model = models::from_gguf(&gguf, &weights).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let mut engine = Engine::new(model, tokenizer, &config(Some(8))).unwrap();
    let first_id = engine.add_request(&first, greedy(4)).unwrap();
    let second_id = engine.add_request(&second, greedy(4)).unwrap();
    let mut finished = run_to_the_end(&mut engine);
    finished.sort_by_key(|&(id, _)| id);
    assert_eq!(finished.len(), 2, "both requests finish");
    assert_eq!(finished[0].0, first_id);
    assert_eq!(finished[1].0, second_id);
    assert_eq!(finished[0].1, alone[0]);
    assert_eq!(finished[1].1, alone[1]);
}

#[test]
fn samples_with_a_temperature_and_stops_at_the_length() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let model = models::from_gguf(&gguf, &weights).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let mut engine = Engine::new(model, tokenizer, &config(Some(8))).unwrap();
    assert_eq!(engine.config().scheduler.max_num_batched_tokens, 8);

    let params = SamplingParams {
        temperature: 0.7,
        max_tokens: 3,
        ignore_eos: true,
        seed: None,
    };
    let outputs: Vec<_> = engine
        .generate(&prompt, params)
        .unwrap()
        .map(|output| output.unwrap())
        .collect();
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0].finish_reason, None);
    assert_eq!(outputs[2].finish_reason, Some(FinishReason::Length));
    assert_eq!(outputs[2].token_ids.len(), 3);
    assert!(!outputs[2].text.is_empty());

    let err = engine
        .add_request(
            &prompt,
            SamplingParams {
                temperature: -1.0,
                ..params
            },
        )
        .err()
        .unwrap();
    assert_eq!(
        err.to_string(),
        "sampling: temperature is below 0; use 0 for the most likely token"
    );
    // The rejected request was never queued, so the engine is idle and a step reads nothing.
    assert!(engine.step().unwrap().is_empty());
}

#[test]
fn a_seeded_request_repeats_its_tokens_and_generate_all_matches_streaming() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let new_engine = |max_num_batched_tokens| {
        Engine::new(
            models::from_gguf(&gguf, &weights).unwrap(),
            Tokenizer::from_gguf(&gguf).unwrap(),
            &Config {
                memory_limit_bytes: Some(1 << 30),
                max_num_batched_tokens,
                ..Config::default()
            },
        )
        .unwrap()
    };
    let mut first = new_engine(Some(8));
    let mut second = new_engine(Some(8));
    let seeded = SamplingParams {
        temperature: 0.9,
        max_tokens: 12,
        ignore_eos: true,
        seed: Some(42),
    };
    let a = first.generate_all(&prompt, seeded).unwrap();
    let b = second.generate_all(&prompt, seeded).unwrap();
    assert_eq!(a.token_ids, b.token_ids);
    assert_eq!(a.token_ids.len(), 12);
    assert_eq!(a.finish_reason, Some(FinishReason::Length));

    // The non-streaming call gives the last output the streaming one gives.
    let streamed: Vec<RequestOutput> = second
        .generate(&prompt, seeded)
        .unwrap()
        .map(|output| output.unwrap())
        .collect();
    assert_eq!(streamed.len(), 12);
    assert_eq!(streamed[11].token_ids, a.token_ids);
    assert_eq!(streamed[0].token_ids.len(), 1);
    assert_eq!(second.config().cache.block_size, 16);
    assert!(second.config().cache.enable_prefix_caching);
}
