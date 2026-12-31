#[path = "common/lookup.rs"]
mod lookup;

use slm_engine::config::Config;
use slm_engine::config::EngineConfig;
use slm_engine::engine::CacheSpec;
use slm_engine::engine::CacheStore;
use slm_engine::engine::EngineCore;
use slm_engine::engine::EngineCoreClient;
use slm_engine::engine::EngineCoreOutput;
use slm_engine::engine::EngineCoreOutputQueue;
use slm_engine::engine::EngineCoreRequest;
use slm_engine::engine::FinishReason;
use slm_engine::engine::ForwardContext;
use slm_engine::engine::StopReason;
use slm_engine::engine::kv_connector;
use slm_engine::models::Model;
use slm_engine::models::ModelInfo;
use slm_engine::sampling::SamplingParams;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::Sender;
use std::sync::mpsc::channel;
use std::thread::JoinHandle;
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Default)]
struct Script {
    pause: Option<(Sender<()>, Receiver<()>)>,
    equal_logits: bool,
    /// Adds one recurrent state group of a single 64-byte page, one pool block.
    state: bool,
}

impl Model for Script {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            name: "script".into(),
            context_length: 1024,
            eos_token_id: 3,
            vocab_size: 4,
            step_bytes_per_token: 8,
            model_bytes: 0,
        }
    }

    fn cache_specs(&self) -> Vec<CacheSpec> {
        let mut specs = vec![CacheSpec::FullAttention {
            layers: 1,
            kv_heads: 1,
            head_dim: 4,
        }];
        if self.state {
            specs.push(CacheSpec::RecurrentState {
                layers: 1,
                bytes_per_sequence: 64,
            });
        }
        specs
    }

    fn forward(&mut self, ctx: &ForwardContext, _: &mut CacheStore<'_>, logits: &mut [f32]) {
        if let Some((started, resume)) = self.pause.take() {
            started.send(()).unwrap();
            resume.recv_timeout(TIMEOUT).unwrap();
        }
        for (row, &i) in logits
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(ctx.logits_indices)
        {
            if self.equal_logits {
                row.copy_from_slice(&[0.0, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
            } else {
                row[ctx.tokens[i as usize] as usize] = 1.0;
            }
        }
    }
}

fn config() -> EngineConfig {
    let mut config = Config {
        max_num_batched_tokens: Some(8),
        block_size: Some(4),
        memory_limit_bytes: Some(80 << 20),
        num_threads: Some(1),
        ..Config::default()
    }
    .resolve(&Script::default())
    .unwrap();
    config.cache.num_blocks = 32;
    config.scheduler.max_model_len = 128;
    config
}

fn request(id: u64, token: u32, length: u32) -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: id,
        prompt_token_ids: vec![token],
        params: SamplingParams {
            max_tokens: length,
            temperature: 0.0,
            ..SamplingParams::default()
        },
        arrival: std::time::Instant::now(),
    }
}

fn receive(queue: &EngineCoreOutputQueue) -> Vec<EngineCoreOutput> {
    queue.recv_timeout(TIMEOUT).unwrap().unwrap().outputs
}

fn shutdown(client: EngineCoreClient, thread: JoinHandle<slm_engine::Result<()>>) {
    drop(client);
    let (done, wait) = channel();
    std::thread::spawn(move || done.send(thread.join()).unwrap());
    wait.recv_timeout(TIMEOUT).unwrap().unwrap().unwrap();
}

#[test]
fn eos_and_an_idle_connector_save_leave_the_core_ready_for_more_work() {
    let mut config = config();
    config.kv_connector = Some("memory_store".into());
    config.cache.enable_prefix_caching = false;
    let (client, outputs, thread) = EngineCore::start(Box::<Script>::default(), config).unwrap();
    for id in 0..3 {
        let mut req = request(id, 3, 10);
        req.prompt_token_ids = vec![3; 4 + id as usize];
        client.add_request(req).unwrap();
        let result = receive(&outputs);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].finish_reason, Some(FinishReason::Stop));
        assert!(result[0].new_token_ids.is_empty());
        assert_eq!(result[0].num_cached_tokens, if id == 0 { 0 } else { 4 });
    }
    shutdown(client, thread);
    assert!(outputs.try_recv().is_err());
}

#[test]
fn an_aborted_final_sample_cannot_release_a_slot_twice() {
    let (started, wait) = channel();
    let (resume, paused) = channel();
    let model = Script {
        pause: Some((started, paused)),
        ..Script::default()
    };
    let (client, outputs, thread) = EngineCore::start(Box::new(model), config()).unwrap();
    client.add_request(request(0, 1, 1)).unwrap();
    wait.recv_timeout(TIMEOUT).unwrap();
    client.abort_requests(&[0]).unwrap();
    client.add_request(request(1, 1, 1)).unwrap();
    client.add_request(request(2, 2, 1)).unwrap();
    resume.send(()).unwrap();
    let batch = receive(&outputs);
    assert_eq!(
        batch.iter().map(|row| row.request_id).collect::<Vec<_>>(),
        [1, 2]
    );
    let mut actual = Vec::new();
    for id in [3, 4] {
        client.add_request(request(id, id as u32 - 2, 1)).unwrap();
    }
    while actual.len() < 2 {
        actual.extend(
            receive(&outputs)
                .into_iter()
                .map(|row| (row.request_id, row.new_token_ids)),
        );
    }
    assert_eq!(actual, [(3, vec![1]), (4, vec![2])]);
    // Nothing the aborted request held leaked: a prompt needing the whole pool still runs.
    let mut whole = request(5, 0, 1);
    whole.prompt_token_ids = vec![0; 127];
    client.add_request(whole).unwrap();
    let row = &receive(&outputs)[0];
    assert_eq!(row.request_id, 5);
    assert_eq!(row.new_token_ids, vec![0]);
    assert_eq!(row.finish_reason, Some(FinishReason::Length));
    shutdown(client, thread);
}

#[test]
fn dropped_sampling_rows_keep_the_survivors_rules() {
    for stopped in [0, 1] {
        let (started, wait) = channel();
        let (resume, paused) = channel();
        let model = Script {
            pause: Some((started, paused)),
            ..Script::default()
        };
        let (client, outputs, thread) = EngineCore::start(Box::new(model), config()).unwrap();
        client.add_request(request(99, 2, 1)).unwrap();
        wait.recv_timeout(TIMEOUT).unwrap();
        for id in 0..3 {
            let mut req = request(id, 1, 3);
            if id == stopped {
                req.params.stop_token_ids.push(1);
            }
            client.add_request(req).unwrap();
        }
        let mut prefill = request(3, 2, 1);
        prefill.prompt_token_ids = vec![2; 12];
        client.add_request(prefill).unwrap();
        resume.send(()).unwrap();
        assert_eq!(receive(&outputs)[0].request_id, 99);
        let mut counts = [0; 4];
        let mut finished = 0;
        while finished < 4 {
            for row in receive(&outputs) {
                counts[row.request_id as usize] += 1;
                if row.request_id == stopped {
                    assert_eq!(row.stop_reason, Some(StopReason::TokenId(1)));
                } else {
                    assert!(row.stop_reason.is_none());
                }
                finished += usize::from(row.finished());
            }
        }
        let mut expected = [3, 3, 3, 1];
        expected[stopped as usize] = 1;
        assert_eq!(counts, expected);
        shutdown(client, thread);
    }
}

#[test]
fn sampling_uses_the_same_draws_inline_and_with_lookahead() {
    let model = || {
        Box::new(Script {
            equal_logits: true,
            ..Script::default()
        })
    };
    let seeded = |id| {
        let mut req = request(id, 0, 6);
        req.params.temperature = 1.0;
        req.params.seed = Some(42);
        req
    };
    let mut core = EngineCore::new(model(), config()).unwrap();
    core.add_request(seeded(1)).unwrap();
    let mut expected = Vec::new();
    while core.has_requests() {
        expected.extend(
            core.step_with_batch_queue()
                .unwrap()
                .outputs
                .remove(0)
                .new_token_ids,
        );
    }
    assert_eq!(expected, [1, 0, 0, 0, 0, 1]);
    let (client, outputs, thread) = EngineCore::start(model(), config()).unwrap();
    client.add_request(seeded(0)).unwrap();
    client.add_request(seeded(1)).unwrap();
    let mut actual = [Vec::new(), Vec::new()];
    while actual.iter().any(|tokens| tokens.len() < 6) {
        for output in receive(&outputs) {
            actual[output.request_id as usize].extend(output.new_token_ids);
        }
    }
    assert_eq!(actual, [expected.clone(), expected]);
    shutdown(client, thread);
}

#[test]
fn a_prompt_the_pool_cannot_serve_alone_is_refused_before_the_queue() {
    let mut config = config();
    // 20 blocks hold (20 − 2 live pages of one block) × 4 tokens for one sequence.
    config.cache.num_blocks = 20;
    config.scheduler.max_model_len = 72;
    let (client, outputs, thread) = EngineCore::start(
        Box::new(Script {
            state: true,
            ..Script::default()
        }),
        config,
    )
    .unwrap();
    // 73 tokens need 19 key/value blocks and 2 of state, more than the pool holds, and
    // would starve the scheduler to death; admission refuses it before it is queued.
    let mut req = request(0, 1, 1);
    req.prompt_token_ids = vec![1; 73];
    assert!(client.add_request(req).is_err());
    client.add_request(request(1, 1, 4)).unwrap();
    let row = &receive(&outputs)[0];
    assert_eq!(row.request_id, 1);
    shutdown(client, thread);
}

#[test]
fn a_sequence_ends_at_the_derived_length_and_the_core_stays_ready() {
    let mut config = config();
    config.cache.num_blocks = 20;
    // The derived bound: (20 blocks − 2 live pages of one block) × 4 tokens.
    config.scheduler.max_model_len = 72;
    let (client, outputs, thread) = EngineCore::start(
        Box::new(Script {
            state: true,
            ..Script::default()
        }),
        config,
    )
    .unwrap();
    client.add_request(request(0, 1, 71)).unwrap();
    let mut reason = None;
    while reason.is_none() {
        for row in receive(&outputs) {
            assert_eq!(row.request_id, 0);
            reason = row.finish_reason;
        }
    }
    assert_eq!(reason, Some(FinishReason::Length));
    // The pool was exactly full at the end; the core still takes work.
    client.add_request(request(1, 2, 1)).unwrap();
    let row = &receive(&outputs)[0];
    assert_eq!(row.request_id, 1);
    assert_eq!(row.new_token_ids, vec![2]);
    shutdown(client, thread);
}

#[test]
fn validation_is_local_and_a_retired_id_can_be_reused() {
    let mut core = EngineCore::new(Box::<Script>::default(), config()).unwrap();
    core.add_request(request(1, 1, 1)).unwrap();
    assert!(core.add_request(request(1, 2, 1)).is_err());
    let mut invalid = request(2, 1, 1);
    invalid.prompt_token_ids.clear();
    assert!(core.add_request(invalid).is_err());
    let mut invalid = request(2, 1, 1);
    invalid.prompt_token_ids = vec![0; 129];
    assert!(core.add_request(invalid).is_err());
    for temperature in [-1.0, f32::NAN, f32::INFINITY] {
        let mut invalid = request(2, 1, 1);
        invalid.params.temperature = temperature;
        assert!(core.add_request(invalid).is_err());
    }
    assert!(core.add_request(request(2, 4, 1)).is_err());
    assert!(core.add_request(request(2, 1, 0)).is_err());
    let mut invalid = request(2, 1, 1);
    invalid.params.stop.push(String::new());
    assert!(core.add_request(invalid).is_err());
    core.add_request(request(2, 2, 1)).unwrap();
    assert_eq!(core.step().unwrap().outputs.len(), 2);
    for _ in 0..1000 {
        core.add_request(request(1, 1, 1)).unwrap();
        assert!(core.step().unwrap().outputs[0].finished());
        assert!(!core.has_requests());
    }
}

#[test]
fn a_pool_shrunk_below_the_configured_length_is_refused_by_both_cores() {
    let mut config = config();
    config.cache.num_blocks = 20;
    config.scheduler.max_model_len = 73;
    let model = || {
        Box::new(Script {
            state: true,
            ..Script::default()
        })
    };
    for error in [
        EngineCore::new(model(), config.clone()).err().unwrap(),
        EngineCore::start(model(), config).err().unwrap(),
    ] {
        assert!(matches!(error, slm_engine::Error::Config(_)));
        assert!(error.to_string().contains("72"), "{error}");
    }
}

#[test]
fn pending_lookup_is_retried_even_without_a_pending_save() {
    kv_connector::register("pending_once", |_| {
        Ok((
            Box::new(lookup::FirstLookup(kv_connector::Matched::Pending)),
            Box::new(kv_connector::NoopConnector),
        ))
    });
    let mut config = config();
    config.kv_connector = Some("pending_once".into());
    let mut core = EngineCore::new(Box::<Script>::default(), config.clone()).unwrap();
    core.add_request(request(0, 1, 1)).unwrap();
    assert!(core.step().unwrap().outputs.is_empty());
    assert!(core.has_requests());
    assert!(core.step().unwrap().outputs[0].finished());

    let (client, outputs, thread) = EngineCore::start(Box::<Script>::default(), config).unwrap();
    client.add_request(request(0, 1, 1)).unwrap();
    assert!(receive(&outputs)[0].finished());
    client.add_request(request(1, 2, 1)).unwrap();
    assert_eq!(receive(&outputs)[0].request_id, 1);
    shutdown(client, thread);
}

#[test]
fn two_in_flight_steps_retire_aborted_and_dropped_rows_once() {
    use slm_engine::Rng;
    use slm_engine::engine::{
        Batch, KVCacheManager, Scheduler, Sequence, SequenceStatus, kv_connector::NoopConnector,
    };
    use std::sync::Arc;

    let mut cfg = config();
    cfg.scheduler.max_num_batched_tokens = 12;
    let mut scheduler = Scheduler::new(cfg.scheduler);
    let (mut cache, _) =
        KVCacheManager::new(&Script::default().cache_specs(), &cfg.cache, false).unwrap();
    let mut sequences = [0, 1, 2].map(|id| {
        scheduler.add(id);
        let params = SamplingParams {
            stop_token_ids: vec![3],
            ..Default::default()
        };
        Sequence::new(id as u64, vec![1; 3], params, Rng::new(0))
    });

    let mut submit = |id, seqs: &mut [Sequence], cache: &mut KVCacheManager| {
        let plan = scheduler
            .schedule(seqs, cache, id == 0, &mut NoopConnector)
            .unwrap();
        let batch = Batch::prepare(cache, seqs, &plan.num_scheduled_tokens, &cfg, id).unwrap();
        assert_eq!(batch.entries().len(), 3);
        Scheduler::update_after_schedule(seqs, batch.entries());
        batch
    };
    let first = submit(0, &mut sequences, &mut cache);
    let second = submit(1, &mut sequences, &mut cache);
    assert_eq!(Arc::strong_count(&sequences[2].params.stop_token_ids), 3);
    assert_eq!(sequences[2].num_computed_tokens, 0);
    sequences[0].status = SequenceStatus::Finished(FinishReason::Aborted);
    let drained = Scheduler::update_from_output(&mut sequences, first.entries(), &[], &mut cache);
    assert!(drained.is_empty());
    assert_eq!(cache.num_cached(), (0, 0));

    sequences[1].status = SequenceStatus::Finished(FinishReason::Stop);
    sequences[2].push(2);
    let drained = Scheduler::update_from_output(&mut sequences, second.entries(), &[1], &mut cache);
    assert_eq!(drained, [0, 1]);
    assert_eq!(
        sequences.each_ref().map(|s| s.num_computed_tokens),
        [0, 3, 4]
    );
    assert_eq!(cache.num_cached(), (1, 0));
}
