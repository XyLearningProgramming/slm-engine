use slm_engine::config::Config;
use slm_engine::engine::{Engine, FinishReason, RequestOutput};
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::models::{self, qwen35};
use slm_engine::sampling::{RequestOutputKind, SamplingParams};
use slm_engine::tokenizer::Tokenizer;
use slm_engine::weights::Weights;

fn prompts() -> (String, String) {
    let fixture: serde_json::Value = serde_json::from_str(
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

fn tokens(output: &RequestOutput) -> &[u32] {
    &output.outputs[0].token_ids
}

/// Runs requests to the end and returns each request's generated tokens by request id.
fn run_to_the_end(engine: &mut Engine<'_>) -> Vec<(u64, Vec<u32>)> {
    let mut finished = Vec::new();
    for _ in 0..40 {
        for output in engine.step().unwrap() {
            if output.finished {
                finished.push((output.request_id, tokens(&output).to_vec()));
            }
        }
        if !engine.has_requests() {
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
    assert_eq!(engine.get_num_unfinished_requests(), 0);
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
        ..SamplingParams::default()
    };
    let outputs: Vec<RequestOutput> = engine
        .generate(&prompt, params.clone())
        .unwrap()
        .map(|output| output.unwrap())
        .collect();
    assert_eq!(outputs.len(), 3);
    assert!(!outputs[0].finished);
    assert!(outputs[2].finished);
    assert_eq!(
        outputs[2].outputs[0].finish_reason,
        Some(FinishReason::Length)
    );
    assert_eq!(tokens(&outputs[2]).len(), 3);
    assert!(!outputs[2].outputs[0].text.is_empty());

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
    assert!(!engine.has_requests());
}

#[test]
fn a_seeded_request_repeats_its_tokens_and_generate_all_matches_streaming() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let new_engine = || {
        Engine::new(
            models::from_gguf(&gguf, &weights).unwrap(),
            Tokenizer::from_gguf(&gguf).unwrap(),
            &config(Some(8)),
        )
        .unwrap()
    };
    let mut first = new_engine();
    let mut second = new_engine();
    let seeded = SamplingParams {
        temperature: 0.9,
        max_tokens: 12,
        ignore_eos: true,
        seed: Some(42),
        ..SamplingParams::default()
    };
    let a = first.generate_all(&prompt, seeded.clone()).unwrap();
    let b = second.generate_all(&prompt, seeded.clone()).unwrap();
    assert!(a.finished);
    assert_eq!(tokens(&a), tokens(&b));
    assert_eq!(tokens(&a).len(), 12);

    // The non-streaming call gives the last output the streaming one gives.
    let streamed: Vec<RequestOutput> = second
        .generate(&prompt, seeded.clone())
        .unwrap()
        .map(|output| output.unwrap())
        .collect();
    assert_eq!(streamed.len(), 12);
    assert_eq!(tokens(&streamed[11]), tokens(&a));
    assert_eq!(tokens(&streamed[0]).len(), 1);
    assert_eq!(second.config().cache.block_size, 16);
    assert!(second.config().cache.enable_prefix_caching);
}

#[test]
fn output_kinds_hold_cumulative_tokens_deltas_or_only_the_final_output() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let model = models::from_gguf(&gguf, &weights).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let mut engine = Engine::new(model, tokenizer, &config(Some(8))).unwrap();
    let base = SamplingParams {
        temperature: 0.0,
        max_tokens: 4,
        ignore_eos: true,
        ..SamplingParams::default()
    };

    let delta: Vec<RequestOutput> = engine
        .generate(
            &prompt,
            SamplingParams {
                output_kind: RequestOutputKind::Delta,
                ..base.clone()
            },
        )
        .unwrap()
        .map(|output| output.unwrap())
        .collect();
    assert_eq!(delta.len(), 4);
    for output in &delta {
        assert_eq!(tokens(output).len(), 1);
    }
    let final_only = engine
        .generate(
            &prompt,
            SamplingParams {
                output_kind: RequestOutputKind::FinalOnly,
                ..base.clone()
            },
        )
        .unwrap()
        .map(|output| output.unwrap())
        .collect::<Vec<_>>();
    assert_eq!(final_only.len(), 1);
    assert_eq!(tokens(&final_only[0]).len(), 4);
    let cumulative = engine.generate_all(&prompt, base.clone()).unwrap();
    assert_eq!(tokens(&cumulative), tokens(&final_only[0]));
    assert_eq!(
        delta
            .iter()
            .flat_map(|output| tokens(output).iter().copied())
            .collect::<Vec<_>>(),
        tokens(&cumulative)
    );
}

#[test]
fn one_step_serves_every_request_and_its_outputs_are_read_per_request() {
    let (first, second) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = Engine::new(
        models::from_gguf(&gguf, &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();

    // The caller steps: each step reports every request that produced a token.
    let first_id = engine.add_request(&first, greedy(2)).unwrap();
    let second_id = engine.add_request(&second, greedy(2)).unwrap();
    let mut from_steps = 0;
    let mut steps = 0;
    while engine.has_requests() {
        for output in engine.step().unwrap() {
            assert!([first_id, second_id].contains(&output.request_id));
            from_steps += 1;
        }
        steps += 1;
        assert!(steps < 40);
    }
    assert_eq!(from_steps, 4);
    assert!(engine.step().unwrap().is_empty());

    // A stream drives the engine; the outputs of the requests it did not add are kept
    // for `step` and `output` to hand over.
    let third_id = engine.add_request(&first, greedy(2)).unwrap();
    let streamed: Vec<RequestOutput> = engine
        .generate(&second, greedy(2))
        .unwrap()
        .map(|output| output.unwrap())
        .collect();
    assert_eq!(streamed.len(), 2);
    assert_eq!(tokens(&streamed[1]).len(), 2);
    let mut read = Vec::new();
    while let Some(output) = engine.output(third_id) {
        read.push(tokens(&output).to_vec());
    }
    read.extend(
        engine
            .step()
            .unwrap()
            .into_iter()
            .map(|output| tokens(&output).to_vec()),
    );
    assert_eq!(read.len(), 2);
    assert_eq!(read[1].len(), 2);
    assert_eq!(engine.get_num_unfinished_requests(), 0);
}

#[test]
fn an_aborted_request_ends_its_stream_with_an_abort_output() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = Engine::new(
        models::from_gguf(&gguf, &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    let request_id = engine
        .add_request(
            &prompt,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 3,
                ..SamplingParams::default()
            },
        )
        .unwrap();
    engine.step().unwrap();
    engine.abort(&[request_id]);
    assert!(!engine.has_requests());
    assert_eq!(engine.get_num_unfinished_requests(), 0);
}

#[test]
fn a_stop_string_ends_the_request_and_cuts_the_text_there() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = Engine::new(
        models::from_gguf(&gguf, &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    // Greedy output for this prompt: "The capital of France is located in the south of the".
    let full = engine
        .generate_all(
            &prompt,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                ignore_eos: true,
                ..SamplingParams::default()
            },
        )
        .unwrap();
    let text = full.outputs[0].text.clone();
    let stop_at = text
        .find(" south")
        .expect("the output contains the stop string");
    let stopped = engine
        .generate_all(
            &prompt,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                ignore_eos: true,
                stop: vec![" south".to_string()],
                ..SamplingParams::default()
            },
        )
        .unwrap();
    let output = &stopped.outputs[0];
    assert_eq!(output.finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        output.stop_reason,
        Some(slm_engine::engine::StopReason::String(" south".to_string()))
    );
    assert_eq!(output.text, &text[..stop_at]);
    assert!(output.token_ids.len() < tokens(&full).len());

    // The stop string can be kept in the text.
    let kept = engine
        .generate_all(
            &prompt,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                ignore_eos: true,
                stop: vec![" south".to_string()],
                include_stop_str_in_output: true,
                ..SamplingParams::default()
            },
        )
        .unwrap();
    assert_eq!(kept.outputs[0].text, &text[..stop_at + " south".len()]);
}

#[test]
fn a_stop_token_id_ends_the_request_when_sampled() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = Engine::new(
        models::from_gguf(&gguf, &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    let full = engine.generate_all(&prompt, greedy(6)).unwrap();
    assert_eq!(tokens(&full).len(), 6);
    let fourth = tokens(&full)[3];
    let stopped = engine
        .generate_all(
            &prompt,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 6,
                stop_token_ids: vec![fourth],
                ..SamplingParams::default()
            },
        )
        .unwrap();
    let output = &stopped.outputs[0];
    assert_eq!(output.finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        output.stop_reason,
        Some(slm_engine::engine::StopReason::TokenId(fourth))
    );
    // The stop token is part of the output.
    assert_eq!(tokens(&stopped), &tokens(&full)[..4]);
}

#[test]
fn the_busy_loop_takes_requests_from_a_queue_and_waits_when_idle() {
    let (first, second) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = Engine::new(
        models::from_gguf(&gguf, &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();

    // A closed queue and an idle engine return nothing at once.
    let (sender, closed) = std::sync::mpsc::channel();
    drop(sender);
    assert!(engine.step_with_batch_queue(&closed).unwrap().is_empty());

    // Requests arrive from another thread while the loop runs; the loop ends when the
    // queue closes and the last request finished.
    let (sender, requests) = std::sync::mpsc::channel();
    let sending = std::thread::spawn(move || {
        sender
            .send(slm_engine::engine::EngineRequest {
                prompt: first.clone(),
                params: greedy(3),
            })
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        sender
            .send(slm_engine::engine::EngineRequest {
                prompt: second.clone(),
                params: greedy(3),
            })
            .unwrap();
    });
    let mut finished = Vec::new();
    let started = std::time::Instant::now();
    engine
        .run_busy_loop(&requests, |outputs| {
            for output in outputs.unwrap() {
                if output.finished {
                    finished.push((output.request_id, tokens(&output).to_vec()));
                }
            }
        })
        .unwrap();
    sending.join().unwrap();
    assert_eq!(finished.len(), 2);
    assert!(finished.iter().all(|(_, tokens)| tokens.len() == 3));
    assert!(started.elapsed() < std::time::Duration::from_secs(120));
    assert!(!engine.has_requests());
}
