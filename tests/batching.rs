mod common;

use common::{prefill, sequence, step};
use serde_json::Value;
use slm_engine::config::Config;
use slm_engine::engine::ModelRunner;
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::layers::sampler;
use slm_engine::models::{self, qwen35};
use slm_engine::sampling::{Rng, SamplingParams};
use slm_engine::weights::Weights;

/// The token ids of the first two fixture prompts.
fn prompt_ids() -> (Vec<u32>, Vec<u32>) {
    let fixture: Value = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/generation_qwen35.json")
            .expect("tests/fixtures/generation_qwen35.json is missing"),
    )
    .unwrap();
    let ids = |case: &Value| -> Vec<u32> {
        case["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect()
    };
    let cases = fixture["cases"].as_array().unwrap();
    (ids(&cases[0]), ids(&cases[1]))
}

fn greedy(logits: &[f32]) -> u32 {
    sampler::sample(logits, &SamplingParams::default(), &mut Rng::new(0)).unwrap()
}

#[test]
fn a_chunked_prompt_equals_one_token_at_a_time() {
    let (prompt, _) = prompt_ids();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut logits = Vec::new();
    for max_num_batched_tokens in [None, Some(1)] {
        let model = models::from_gguf(&gguf, &weights).unwrap();
        let config = Config {
            memory_limit_bytes: Some(1 << 30),
            max_num_batched_tokens,
            max_num_seqs: Some(1),
            ..Config::default()
        }
        .resolve(model.as_ref())
        .unwrap();
        let mut runner = ModelRunner::new(model, config).unwrap();
        let mut sequence = sequence(prompt.clone());
        let row = prefill(&mut runner, &mut sequence);
        logits.push(runner.logits(row).to_vec());
    }
    let largest = logits[0]
        .iter()
        .zip(&logits[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert_eq!(logits[0], logits[1], "largest difference {largest}");
}

#[test]
fn a_mixed_step_matches_each_sequence_alone() {
    let (prompt_a, prompt_b) = prompt_ids();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();

    let mut alone = Vec::new();
    for prompt in [&prompt_a, &prompt_b] {
        let model = models::from_gguf(&gguf, &weights).unwrap();
        let config = Config {
            memory_limit_bytes: Some(1 << 30),
            max_num_batched_tokens: Some(16),
            ..Config::default()
        }
        .resolve(model.as_ref())
        .unwrap();
        let mut runner = ModelRunner::new(model, config).unwrap();
        let mut sequence = sequence(prompt.clone());
        let row = prefill(&mut runner, &mut sequence);
        if alone.is_empty() {
            sequence.push(greedy(runner.logits(row)));
            let done = step(&mut runner, std::slice::from_mut(&mut sequence), &[(0, 1)]);
            alone.push(runner.logits(done[0].1).to_vec());
        } else {
            alone.push(runner.logits(row).to_vec());
        }
    }

    let model = models::from_gguf(&gguf, &weights).unwrap();
    let config = Config {
        memory_limit_bytes: Some(1 << 30),
        max_num_batched_tokens: Some(16),
        ..Config::default()
    }
    .resolve(model.as_ref())
    .unwrap();
    let budget = config.scheduler.max_num_batched_tokens;
    let mut runner = ModelRunner::new(model, config).unwrap();
    let mut decoding = sequence(prompt_a);
    let row = prefill(&mut runner, &mut decoding);
    decoding.push(greedy(runner.logits(row)));
    let prefilling = sequence(prompt_b);
    let mut sequences = [decoding, prefilling];
    let mut remaining = sequences[1].num_prompt_tokens();
    let mut mixed = (None, None);
    while remaining > 0 {
        let count = remaining.min(budget - 1);
        let done = step(&mut runner, &mut sequences, &[(0, 1), (1, count)]);
        for &(index, row) in &done {
            let logits = runner.logits(row).to_vec();
            if index == 0 {
                mixed.0 = Some(logits);
            } else {
                mixed.1 = Some(logits);
            }
        }
        remaining -= count;
    }
    assert_eq!(mixed.0.unwrap(), alone[0]);
    assert_eq!(mixed.1.unwrap(), alone[1]);
}
