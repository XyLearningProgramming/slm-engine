use slm_engine::config::Config;
use slm_engine::engine::AsyncLLM;
use slm_engine::engine::FinishReason;
use slm_engine::engine::RequestOutput;
use slm_engine::gguf::Gguf;
use slm_engine::hub::model_path;
use slm_engine::models;
use slm_engine::models::qwen35;
use slm_engine::sampling::RequestOutputKind;
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;
use slm_engine::weights::Weights;
use std::collections::HashMap;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::TryRecvError;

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

/// Reads a request's outputs until it stops and returns its final output.
fn to_the_end(
    engine: &mut AsyncLLM,
    collector: &slm_engine::engine::RequestOutputCollector,
) -> RequestOutput {
    loop {
        let output = engine.get(collector).unwrap();
        if output.finished {
            return output;
        }
    }
}

#[test]
fn samples_with_a_temperature_and_stops_at_the_length() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let mut engine = AsyncLLM::new(model, tokenizer, &config(Some(8))).unwrap();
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
}

#[test]
fn a_seeded_request_repeats_its_tokens_and_generate_all_matches_streaming() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let new_engine = || {
        AsyncLLM::new(
            models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap(),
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
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let mut engine = AsyncLLM::new(model, tokenizer, &config(Some(8))).unwrap();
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
fn an_aborted_request_ends_with_an_abort_output() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = AsyncLLM::new(
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    let collector = engine
        .add_request(
            &prompt,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 3,
                ..SamplingParams::default()
            },
        )
        .unwrap();
    // The request has produced one token when it is aborted; its reader gets a final output.
    let first = engine.get(&collector).unwrap();
    assert!(!first.finished);
    engine.abort(&[collector.request_id()]);
    let output = engine.get(&collector).unwrap();
    assert!(output.finished);
    assert_eq!(output.outputs[0].finish_reason, Some(FinishReason::Aborted));
    assert_eq!(engine.get_num_unfinished_requests(), 0);
}

#[test]
fn two_requests_added_together_are_both_read_to_the_end() {
    let (first, second) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = AsyncLLM::new(
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    let a = engine.add_request(&first, greedy(3)).unwrap();
    let b = engine.add_request(&second, greedy(3)).unwrap();
    let mut outputs = Vec::new();
    for collector in [&a, &b] {
        loop {
            let output = engine.get(collector).unwrap();
            let last = output.finished;
            outputs.push((output.request_id, tokens(&output).to_vec()));
            if last {
                break;
            }
        }
    }
    let finished: Vec<_> = outputs.iter().filter(|(_, t)| t.len() == 3).collect();
    assert_eq!(finished.len(), 2);
    assert_eq!(engine.get_num_unfinished_requests(), 0);
}

#[test]
fn the_core_runs_on_its_own_thread_waits_when_idle_and_steps_while_requests_run() {
    use slm_engine::engine::EngineCore;
    use slm_engine::engine::EngineCoreRequest;
    use std::time::Duration;
    use std::time::Instant;

    let (first, second) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let engine_config = config(None).resolve(model.as_ref()).unwrap();
    let (client, outputs, thread) = EngineCore::start(model, engine_config).unwrap();
    assert_ne!(client.thread(), std::thread::current().id());

    // Idle: the core waits on its queue and produces nothing.
    std::thread::sleep(Duration::from_millis(300));
    assert!(matches!(outputs.try_recv(), Err(TryRecvError::Empty)));
    assert!(!thread.is_finished());

    // Requests from another thread are stepped while they run, and each finished request
    // reports its last token.
    let sender = std::thread::spawn(move || {
        for (id, prompt) in [(0u64, first), (1, second)] {
            let tokens = tokenizer.encode(&prompt).unwrap();
            client
                .add_request(EngineCoreRequest {
                    request_id: id,
                    prompt_token_ids: tokens,
                    params: greedy(3),
                    arrival: std::time::Instant::now(),
                })
                .unwrap();
        }
        client
    });
    let started = Instant::now();
    let mut finished = Vec::new();
    read_finished(&outputs, &mut finished);
    let client = sender.join().unwrap();
    finished.sort();
    assert_eq!(finished, [(0, 3), (1, 3)]);
    assert!(started.elapsed() < Duration::from_secs(120));

    // Dropping the last handle closes the queue; the core ends once nothing is left.
    drop(client);
    assert!(thread.join().unwrap().is_ok());
}

/// Reads step outputs until two requests finished, counting their tokens.
fn read_finished(
    outputs: &Receiver<Result<slm_engine::engine::EngineCoreOutputs, slm_engine::error::Error>>,
    finished: &mut Vec<(u64, usize)>,
) {
    let mut tokens: HashMap<u64, usize> = HashMap::new();
    while finished.len() < 2 {
        let step = outputs.recv().unwrap().unwrap();
        for output in step.outputs {
            *tokens.entry(output.request_id).or_default() += output.new_token_ids.len();
            if output.finished() {
                finished.push((output.request_id, tokens[&output.request_id]));
            }
        }
    }
}

#[test]
fn two_requests_together_generate_what_each_generates_alone() {
    let (first, second) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();

    let mut alone = Vec::new();
    for prompt in [&first, &second] {
        let mut engine = AsyncLLM::new(
            models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap(),
            Tokenizer::from_gguf(&gguf).unwrap(),
            &config(None),
        )
        .unwrap();
        alone.push(tokens(&engine.generate_all(prompt, greedy(4)).unwrap()).to_vec());
    }

    let mut engine = AsyncLLM::new(
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    let a = engine.add_request(&first, greedy(4)).unwrap();
    let b = engine.add_request(&second, greedy(4)).unwrap();
    let final_a = to_the_end(&mut engine, &a);
    let final_b = to_the_end(&mut engine, &b);
    assert_eq!(tokens(&final_a), alone[0]);
    assert_eq!(tokens(&final_b), alone[1]);
}

#[test]
fn a_stop_string_ends_the_request_and_cuts_the_text_there() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = AsyncLLM::new(
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    // The kernels pick different continuations at close calls, so the stop string is the
    // second word of this build's own greedy output, cut wherever it first occurs.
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
    let stop = text
        .split(' ')
        .nth(1)
        .expect("an answer of at least two words")
        .to_string();
    let stop_at = text.find(&stop).expect("the stop string occurs");
    let stopped = engine
        .generate_all(
            &prompt,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 8,
                ignore_eos: true,
                stop: vec![stop.clone()],
                ..SamplingParams::default()
            },
        )
        .unwrap();
    let output = &stopped.outputs[0];
    assert_eq!(output.finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        output.stop_reason,
        Some(slm_engine::engine::StopReason::String(stop.clone()))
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
                stop: vec![stop.clone()],
                include_stop_str_in_output: true,
                ..SamplingParams::default()
            },
        )
        .unwrap();
    assert_eq!(kept.outputs[0].text, &text[..stop_at + stop.len()]);
}

#[test]
fn a_stop_token_id_ends_the_request_when_sampled() {
    let (prompt, _) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let mut engine = AsyncLLM::new(
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap(),
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    let full = engine.generate_all(&prompt, greedy(6)).unwrap();
    assert_eq!(tokens(&full).len(), 6);
    // The kernels pick different continuations at close calls, so the stop id is one of
    // this build's own tokens: the last whose first occurrence is at itself.
    let ids = tokens(&full).to_vec();
    let stop_at = (0..ids.len())
        .rev()
        .find(|&i| !ids[..i].contains(&ids[i]))
        .unwrap_or(0);
    let stop = ids[stop_at];
    let stopped = engine
        .generate_all(
            &prompt,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 6,
                stop_token_ids: vec![stop],
                ..SamplingParams::default()
            },
        )
        .unwrap();
    let output = &stopped.outputs[0];
    assert_eq!(output.finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        output.stop_reason,
        Some(slm_engine::engine::StopReason::TokenId(stop))
    );
    // The stop token is part of the output.
    assert_eq!(tokens(&stopped), &ids[..stop_at + 1]);
}

#[test]
fn the_memory_report_matches_the_resolved_settings() {
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let info = model.info();
    let engine = AsyncLLM::new(
        model,
        Tokenizer::from_gguf(&gguf).unwrap(),
        &config(Some(8)),
    )
    .unwrap();
    let config = engine.config();
    let memory = engine.memory();
    assert_eq!(memory.model_bytes, info.model_bytes);
    assert_eq!(
        memory.cache_bytes,
        (config.cache.num_blocks * config.cache.bytes_per_block) as u64
    );
    assert_eq!(
        memory.step_bytes,
        (config.scheduler.max_num_batched_tokens * info.step_bytes_per_token
            + config.scheduler.max_num_seqs * info.vocab_size as usize * 4) as u64
    );
    assert!(memory.total_bytes() >= memory.model_bytes);
}

#[test]
fn steps_scheduled_ahead_give_what_the_in_process_core_gives() {
    use slm_engine::engine::EngineCore;
    use slm_engine::engine::EngineCoreRequest;

    let (first, second) = prompts();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let first_ids = tokenizer.encode(&first).unwrap();
    let second_ids = tokenizer.encode(&second).unwrap();

    // In process: each batch runs on the calling thread as it is scheduled, one step behind.
    let mut in_process = Vec::new();
    for (id, prompt) in [(0u64, &first_ids), (1, &second_ids)] {
        let model =
            models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
        let engine_config = config(Some(8)).resolve(model.as_ref()).unwrap();
        let mut core = EngineCore::new(model, engine_config).unwrap();
        core.add_request(EngineCoreRequest {
            request_id: id,
            prompt_token_ids: prompt.clone(),
            params: greedy(5),
            arrival: std::time::Instant::now(),
        })
        .unwrap();
        let mut tokens = Vec::new();
        for _ in 0..40 {
            let outputs = core.step().unwrap();
            for output in outputs.outputs {
                let finished = output.finished();
                tokens.extend(output.new_token_ids);
                if finished {
                    in_process.push(tokens.clone());
                }
            }
        }
    }

    // On its own thread: the next step is prepared while the model runs the one before,
    // with a placeholder token the model runner fills from that step's sample.
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let engine_config = config(Some(8)).resolve(model.as_ref()).unwrap();
    let (client, outputs, thread) = EngineCore::start(model, engine_config).unwrap();
    for (id, prompt) in [(0u64, &first_ids), (1, &second_ids)] {
        client
            .add_request(EngineCoreRequest {
                request_id: id,
                prompt_token_ids: prompt.clone(),
                params: greedy(5),
                arrival: std::time::Instant::now(),
            })
            .unwrap();
    }
    let mut ahead: Vec<(u64, Vec<u32>)> = Vec::new();
    let mut tokens: HashMap<u64, Vec<u32>> = HashMap::new();
    while ahead.len() < 2 {
        for output in outputs.recv().unwrap().unwrap().outputs {
            let finished = output.finished();
            let ids = output.new_token_ids;
            let produced = tokens.entry(output.request_id).or_default();
            if !ids.is_empty() {
                produced.extend(ids);
            }
            if finished {
                ahead.push((output.request_id, produced.clone()));
            }
        }
    }
    drop(client);
    assert!(thread.join().unwrap().is_ok());

    ahead.sort();
    assert_eq!(
        ahead,
        [(0, in_process[0].clone()), (1, in_process[1].clone())]
    );
}

#[test]
fn qwen35_reuses_disk_state_with_the_ram_prefix_cache_off() {
    let dir = tempfile::tempdir().unwrap();
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let model =
        models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let cfg = Config {
        enable_prefix_caching: Some(false),
        local_ssd: Some(slm_engine::LocalSsdConfig {
            directory: dir.path().into(),
            capacity_bytes: 64 << 20,
        }),
        ..config(Some(16))
    };
    let mut engine = AsyncLLM::new(model, tokenizer, &cfg).unwrap();
    let prompt = "1 + 1 = 2, 2 + 2 = 4, 4 + 4 =";
    let cold = engine.generate_all(prompt, greedy(3)).unwrap();
    assert_eq!(cold.num_cached_tokens, 0);
    let warm = engine.generate_all(prompt, greedy(3)).unwrap();
    assert_eq!(warm.num_cached_tokens, 16);
    assert_eq!(tokens(&warm), tokens(&cold));
    assert_eq!(
        engine.config().cache.kv_cache_dtype,
        slm_engine::kernels::CacheFormat::Q4
    );
    assert_eq!(engine.memory().connector_bytes, 2 * 16 * 61_440);
    assert!(engine.memory().total_bytes() < 1 << 30);
}

#[test]
fn q4_siblings_resume_from_a_fallback_then_the_exact_junction() {
    let gguf = Gguf::open(model_path(qwen35::MODEL_QWEN3_5_0_8B).unwrap()).unwrap();
    let weights = Weights::from_gguf(&gguf).unwrap();
    let make_engine = |cache| {
        let model =
            models::from_config(models::ModelConfig::from_gguf(&gguf).unwrap(), &weights).unwrap();
        let cfg = Config {
            kv_cache_dtype: Some(slm_engine::kernels::CacheFormat::Q4),
            enable_prefix_caching: Some(cache),
            ..config(Some(128))
        };
        AsyncLLM::new(model, Tokenizer::from_gguf(&gguf).unwrap(), &cfg).unwrap()
    };
    let prompt = |word: &str| format!("{} {word}{}", " hello".repeat(256), " world".repeat(18));
    let mut cached = make_engine(true);
    let first = cached.generate_all(&prompt("one"), greedy(2)).unwrap();
    assert_eq!(first.num_cached_tokens, 0);
    let second = cached.generate_all(&prompt("two"), greedy(2)).unwrap();
    assert_eq!(second.num_cached_tokens, 128);
    let third = cached.generate_all(&prompt("three"), greedy(2)).unwrap();
    assert_eq!(third.num_cached_tokens, 256);
    drop(cached);

    let mut cold = make_engine(false);
    for (word, hit) in [("two", second), ("three", third)] {
        let answer = cold.generate_all(&prompt(word), greedy(2)).unwrap();
        assert_eq!(tokens(&hit), tokens(&answer));
    }
}
