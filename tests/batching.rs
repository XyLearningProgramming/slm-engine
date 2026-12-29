mod common;

use common::prefill;
use serde_json::Value;
use slm_engine::config::Config;
use slm_engine::engine::ModelRunner;
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::layers::sampler;
use slm_engine::models::{self, qwen35};
use slm_engine::sampling::SamplingParams;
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

#[test]
fn a_chunked_prompt_equals_one_token_at_a_time() {
    let (prompt, _) = prompt_ids();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut logits = Vec::new();
    for config in [
        Config::default(),
        Config {
            max_num_batched_tokens: 1,
            ..Config::default()
        },
    ] {
        let model = models::from_gguf(&gguf, &weights).unwrap();
        let mut runner = ModelRunner::new(model, &config).unwrap();
        let mut sequence = runner.add(prompt.clone()).unwrap();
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
    let config = Config {
        max_num_batched_tokens: 16,
        ..Config::default()
    };
    let params = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();

    let mut alone = Vec::new();
    for prompt in [&prompt_a, &prompt_b] {
        let model = models::from_gguf(&gguf, &weights).unwrap();
        let mut runner = ModelRunner::new(model, &config).unwrap();
        let mut sequence = runner.add(prompt.clone()).unwrap();
        let row = prefill(&mut runner, &mut sequence);
        if alone.is_empty() {
            sequence.push(sampler::sample(runner.logits(row), &params).unwrap());
            let done = runner
                .forward(std::slice::from_mut(&mut sequence), &[1])
                .unwrap();
            alone.push(runner.logits(done[0].1).to_vec());
        } else {
            alone.push(runner.logits(row).to_vec());
        }
    }

    let model = models::from_gguf(&gguf, &weights).unwrap();
    let mut runner = ModelRunner::new(model, &config).unwrap();
    let mut decoding = runner.add(prompt_a).unwrap();
    let row = prefill(&mut runner, &mut decoding);
    decoding.push(sampler::sample(runner.logits(row), &params).unwrap());
    let prefilling = runner.add(prompt_b).unwrap();
    let mut sequences = [decoding, prefilling];
    let mut remaining = sequences[1].tokens();
    let mut mixed = (None, None);
    while remaining > 0 {
        let count = remaining.min(config.max_num_batched_tokens - 1);
        let done = runner.forward(&mut sequences, &[1, count]).unwrap();
        for &(sequence, row) in &done {
            let logits = runner.logits(row).to_vec();
            if sequence == 0 {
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
