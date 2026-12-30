mod common;

use common::Runner;
use common::prefill;
use common::sequence;
use common::step;
use serde_json::Value;
use slm_engine::config::Config;
use slm_engine::engine::Sequence;
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::layers::sampler;
use slm_engine::models;
use slm_engine::models::qwen35;
use slm_engine::sampling::Rng;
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

fn greedy(logits: &[f32]) -> u32 {
    let params = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    sampler::sample(logits, &params, &mut Rng::new(0)).unwrap()
}

#[test]
fn a_chunked_prompt_equals_one_token_at_a_time() {
    let (prompt, _) = prompt_ids();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut logits = Vec::new();
    for (block_size, max_num_batched_tokens) in [(16, None), (8, Some(1)), (4, Some(3))] {
        let model =
            models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
        let config = Config {
            memory_limit_bytes: Some(1 << 30),
            block_size: Some(block_size),
            max_num_batched_tokens,
            max_num_seqs: Some(1),
            ..Config::default()
        }
        .resolve(model.as_ref())
        .unwrap();
        let mut runner = Runner::new(model, config).unwrap();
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
    assert_eq!(logits[0], logits[2]);
}

#[test]
fn a_mixed_step_matches_each_sequence_alone() {
    let (prompt_a, prompt_b) = prompt_ids();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();

    let mut alone = Vec::new();
    for prompt in [&prompt_a, &prompt_b] {
        let model =
            models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
        let config = Config {
            memory_limit_bytes: Some(1 << 30),
            max_num_batched_tokens: Some(16),
            ..Config::default()
        }
        .resolve(model.as_ref())
        .unwrap();
        let mut runner = Runner::new(model, config).unwrap();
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

    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let config = Config {
        memory_limit_bytes: Some(1 << 30),
        max_num_batched_tokens: Some(16),
        ..Config::default()
    }
    .resolve(model.as_ref())
    .unwrap();
    let budget = config.scheduler.max_num_batched_tokens;
    let mut runner = Runner::new(model, config).unwrap();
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

/// Reads a prompt through the scheduler and the runner as the engine does and returns the
/// logits of its last token and the number of tokens the cache spared.
fn read_prompt(
    runner: &mut Runner,
    scheduler: &mut slm_engine::engine::Scheduler,
    sequence: &mut Sequence,
) -> (Vec<f32>, usize) {
    scheduler.add(0);
    let (logits, cached) = loop {
        let output = scheduler
            .schedule(
                std::slice::from_mut(sequence),
                &mut runner.cache,
                true,
                &mut slm_engine::engine::kv_connector::NoopConnector,
            )
            .unwrap();
        assert!(!output.num_scheduled_tokens.is_empty());
        runner.fresh.extend(output.fresh_pages);
        let done = common::execute(
            runner,
            std::slice::from_mut(sequence),
            &output.num_scheduled_tokens,
        );
        if let Some(&(_, row)) = done.last() {
            break (runner.logits(row).to_vec(), sequence.num_cached_tokens);
        }
    };
    scheduler.remove(0);
    (logits, cached)
}

#[test]
fn a_follow_up_turn_reuses_the_earlier_tokens_and_matches_computing_them_again() {
    let (prompt, _) = prompt_ids();
    // Exactly three blocks of sixteen tokens, so the first turn's prompt ends on a boundary.
    let first: Vec<u32> = (0..48).map(|i| prompt[i % prompt.len()]).collect();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();

    // The first turn reads the prompt and goes on for six tokens.
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let config = Config {
        memory_limit_bytes: Some(1 << 30),
        ..Config::default()
    }
    .resolve(model.as_ref())
    .unwrap();
    assert_eq!(config.cache.block_size, 16);
    assert!(config.cache.enable_prefix_caching);
    let mut runner = Runner::new(model, config.clone()).unwrap();
    let mut scheduler = slm_engine::engine::Scheduler::new(config.scheduler);
    let mut turn = sequence(first.clone());
    turn.set_block_size(16);
    let (logits, cached) = read_prompt(&mut runner, &mut scheduler, &mut turn);
    assert_eq!(cached, 0);
    let mut follow_up = first;
    let mut last = logits;
    for _ in 0..6 {
        let token = greedy(&last);
        turn.push(token);
        follow_up.push(token);
        let row = step(&mut runner, std::slice::from_mut(&mut turn), &[(0, 1)])[0].1;
        last = runner.logits(row).to_vec();
    }
    assert_eq!(runner.cache.num_cached(), (3, 1));
    runner.free(&mut turn);

    // The follow-up turn starts with those 48 tokens read, and the logits after the turn are
    // those of reading everything again.
    let mut again = sequence(follow_up.clone());
    again.set_block_size(16);
    let (reused, cached) = read_prompt(&mut runner, &mut scheduler, &mut again);
    assert_eq!(cached, 48);
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let config = Config {
        memory_limit_bytes: Some(1 << 30),
        enable_prefix_caching: Some(false),
        ..Config::default()
    }
    .resolve(model.as_ref())
    .unwrap();
    assert!(!config.cache.enable_prefix_caching);
    let mut runner = Runner::new(model, config.clone()).unwrap();
    let mut scheduler = slm_engine::engine::Scheduler::new(config.scheduler);
    let mut fresh = sequence(follow_up);
    fresh.set_block_size(16);
    let (computed, cached) = read_prompt(&mut runner, &mut scheduler, &mut fresh);
    assert_eq!(cached, 0);
    let largest = reused
        .iter()
        .zip(&computed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert_eq!(reused, computed, "largest difference {largest}");
}

#[test]
fn the_thread_count_does_not_change_the_logits() {
    let (prompt, _) = prompt_ids();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut logits = Vec::new();
    for count in [1, 2] {
        let model =
            models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
        let config = Config {
            num_threads: Some(count),
            memory_limit_bytes: Some(1 << 30),
            max_num_batched_tokens: Some(16),
            ..Config::default()
        }
        .resolve(model.as_ref())
        .unwrap();
        let mut runner = Runner::new(model, config).unwrap();
        let mut sequence = sequence(prompt.clone());
        let row = prefill(&mut runner, &mut sequence);
        logits.push(runner.logits(row).to_vec());
        runner.free(&mut sequence);
    }
    let largest = logits[0]
        .iter()
        .zip(&logits[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert_eq!(logits[0], logits[1], "largest difference {largest}");
}

#[test]
fn four_selected_rows_equal_their_individual_logits() {
    let (prompt, _) = prompt_ids();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let config = Config {
        num_threads: Some(2),
        max_num_batched_tokens: Some(16),
        memory_limit_bytes: Some(1 << 30),
        ..Config::default()
    }
    .resolve(model.as_ref())
    .unwrap();
    let mut runner = Runner::new(model, config).unwrap();
    let mut sequences = Vec::new();
    let mut expected = Vec::new();
    for len in 2..=5 {
        let tokens: Vec<_> = prompt.iter().copied().cycle().take(len).collect();
        let mut single = sequence(tokens.clone());
        let row = prefill(&mut runner, &mut single);
        expected.push(runner.logits(row).to_vec());
        runner.free(&mut single);
        sequences.push(sequence(tokens));
    }
    let rows = step(
        &mut runner,
        &mut sequences,
        &[(0, 2), (1, 3), (2, 4), (3, 5)],
    );
    assert_eq!(rows.len(), 4);
    for (index, row) in rows {
        assert!(
            runner.logits(row) == expected[index],
            "different logits for row {index}"
        );
    }
}

#[test]
fn steps_with_zero_and_one_sampled_rows_match_one_token_at_a_time() {
    let (prompt, _) = prompt_ids();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    // A prompt chunk that does not reach the sequence's last token samples no row: every step
    // but the last of a chunked run, and every step but the last of a one-token run.
    let mut logits = Vec::new();
    for budget in [1, 2] {
        let model =
            models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
        let config = Config {
            memory_limit_bytes: Some(1 << 30),
            max_num_batched_tokens: Some(budget),
            max_num_seqs: Some(1),
            ..Config::default()
        }
        .resolve(model.as_ref())
        .unwrap();
        let mut runner = Runner::new(model, config).unwrap();
        let mut sequence = sequence(prompt.clone());
        let mut remaining = sequence.num_prompt_tokens();
        let mut last = None;
        while remaining > 0 {
            let count = remaining.min(budget);
            let done = step(
                &mut runner,
                std::slice::from_mut(&mut sequence),
                &[(0, count)],
            );
            if remaining > count {
                assert!(
                    done.is_empty(),
                    "a step that samples no row returned {done:?}"
                );
            } else {
                assert_eq!(done.len(), 1);
                last = Some(done[0].1);
            }
            remaining -= count;
        }
        let prompt_logits = runner
            .logits(last.expect("the last chunk samples"))
            .to_vec();
        sequence.push(greedy(&prompt_logits));
        let done = step(&mut runner, std::slice::from_mut(&mut sequence), &[(0, 1)]);
        assert_eq!(done.len(), 1);
        logits.push((prompt_logits, runner.logits(done[0].1).to_vec()));
    }
    assert_eq!(logits[0].0, logits[1].0, "the prompt's logits differ");
    assert_eq!(logits[0].1, logits[1].1, "the next token's logits differ");
}
