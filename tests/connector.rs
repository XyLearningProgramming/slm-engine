//! Cached and cold execution must agree on both KV rows and every state fragment.

#[path = "common/lookup.rs"]
mod lookup;

use log::LevelFilter;
use log::Log;
use log::Metadata;
use log::Record;
use slm_engine::config::Config;
use slm_engine::engine::CacheSpec;
use slm_engine::engine::CacheStore;
use slm_engine::engine::EngineCore;
use slm_engine::engine::EngineCoreRequest;
use slm_engine::engine::ForwardContext;
use slm_engine::engine::KVCacheManager;
use slm_engine::engine::kv_connector;
use slm_engine::models::Model;
use slm_engine::models::ModelInfo;
use slm_engine::sampling::SamplingParams;
use std::sync::Arc;
use std::sync::Mutex;

const VOCAB: usize = 32;
const BLOCK_BYTES: usize = 64;

struct MockModel;

impl Model for MockModel {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            name: "mock".into(),
            context_length: 1024,
            eos_token_id: u32::MAX,
            vocab_size: VOCAB as u32,
            step_bytes_per_token: 8,
            model_bytes: 0,
        }
    }

    fn cache_specs(&self) -> Vec<CacheSpec> {
        vec![
            CacheSpec::FullAttention {
                layers: 2,
                kv_heads: 1,
                head_dim: 2,
            },
            CacheSpec::RecurrentState {
                layers: 1,
                bytes_per_sequence: 100,
            },
        ]
    }

    fn forward(&mut self, ctx: &ForwardContext, caches: &mut CacheStore<'_>, logits: &mut [f32]) {
        let layout = caches.layout();
        // The key/value rows first and the state pages after: each borrow takes the whole store.
        let mut sums = Vec::with_capacity(ctx.sequences());
        for b in 0..ctx.sequences() {
            let start = ctx.queries[b] as usize;
            let end = ctx.queries[b + 1] as usize;
            let (k, v) = caches.kv(1);
            let mut sum = 0;
            for pos in 0..ctx.positions[start] as usize {
                let at = layout.row_offset(ctx.block_table(b), pos);
                assert_eq!(v[at], k[at] + 1);
                sum += usize::from(k[at]);
            }
            for i in start..end {
                let at = layout.slot_offset(ctx.slot_mapping[i]);
                k[at] = ctx.tokens[i] as u8;
                v[at] = k[at] + 1;
            }
            sums.push(sum);
        }

        let mut pages = caches.state_pages((0, 0), ctx);
        let mut rows = logits.as_chunks_mut::<VOCAB>().0.iter_mut();
        for (b, &sum) in sums.iter().enumerate() {
            let start = ctx.queries[b] as usize;
            let end = ctx.queries[b + 1] as usize;
            let (previous, written) = pages.sequence(b);
            let mut state = 0;
            for (i, piece) in previous.iter().enumerate() {
                let value = piece[0] as usize;
                assert_eq!(value, sum * (i + 1), "state fragment {i}");
                state += value;
            }
            let added = ctx.tokens[start..end]
                .iter()
                .map(|&t| t as usize)
                .sum::<usize>();
            for (i, piece) in written.iter_mut().enumerate() {
                piece.fill(((sum + added) * (i + 1)) as f32);
            }
            if ctx.logits_indices.contains(&((end - 1) as u32)) {
                let row = rows.next().unwrap();
                row.fill(0.0);
                row[(state + 10 * added) % VOCAB] = 1.0;
            }
        }
        assert!(rows.next().is_none());
    }
}

fn config(blocks: usize, connector: Option<&str>, prefix_caching: bool) -> Config {
    let memory = (64 << 20) + 2 * VOCAB * 4 + 4 * 8 + blocks * BLOCK_BYTES;
    Config {
        memory_limit_bytes: Some(memory as u64),
        memory_utilization: Some(1.0),
        num_threads: Some(1),
        max_num_batched_tokens: Some(4),
        max_num_seqs: Some(2),
        block_size: Some(4),
        enable_prefix_caching: Some(prefix_caching),
        kv_connector: connector.map(str::to_string),
        ..Config::default()
    }
}

fn core(blocks: usize, connector: Option<&str>, prefix_caching: bool) -> EngineCore {
    let config = config(blocks, connector, prefix_caching)
        .resolve(&MockModel)
        .unwrap();
    assert_eq!(config.cache.num_blocks, blocks);
    EngineCore::new(Box::new(MockModel), config).unwrap()
}

fn request(id: u64, prompt: Vec<u32>) -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: id,
        prompt_token_ids: prompt,
        params: SamplingParams {
            temperature: 0.0,
            max_tokens: 2,
            ..SamplingParams::default()
        },
        arrival: std::time::Instant::now(),
    }
}

fn shared_config(blocks: usize, on: bool) -> Config {
    let memory = (64 << 20) + VOCAB * 4 + 16 * 8 + blocks * BLOCK_BYTES;
    Config {
        memory_limit_bytes: Some(memory as u64),
        memory_utilization: Some(1.0),
        num_threads: Some(1),
        max_num_batched_tokens: Some(16),
        max_num_seqs: Some(1),
        block_size: Some(4),
        enable_prefix_caching: Some(true),
        enable_mamba_shared_prefix_checkpoint: Some(on),
        ..Config::default()
    }
}

fn shared_core(blocks: usize, on: bool) -> EngineCore {
    let config = shared_config(blocks, on).resolve(&MockModel).unwrap();
    assert_eq!(config.cache.num_blocks, blocks);
    EngineCore::new(Box::new(MockModel), config).unwrap()
}

/// Steps the core until the request finished, returning its tokens, the tokens a cache
/// spared it and how many steps it took.
fn to_the_end_counted(core: &mut EngineCore, id: u64) -> (Vec<u32>, usize, usize) {
    let mut tokens = Vec::new();
    let mut cached = None;
    for steps in 1..=128 {
        let mut finished = false;
        for output in core.step().unwrap().outputs {
            if output.request_id == id {
                tokens.extend(&output.new_token_ids);
                cached = cached.or(Some(output.num_cached_tokens));
                finished |= output.finished();
            }
        }
        if finished {
            return (tokens, cached.unwrap_or(0), steps);
        }
    }
    panic!("the request did not finish");
}

/// Steps the core until the request finished and returns its tokens and the tokens a cache
/// or a store spared it.
fn to_the_end(core: &mut EngineCore, id: u64) -> (Vec<u32>, usize) {
    let mut tokens = Vec::new();
    let mut cached = None;
    for _ in 0..64 {
        for output in core.step().unwrap().outputs {
            if output.request_id == id {
                tokens.extend(output.new_token_ids);
                cached = cached.or(Some(output.num_cached_tokens));
            }
        }
        if let (Some(cached), 2) = (cached, tokens.len()) {
            return (tokens, cached);
        }
    }
    panic!("the request did not finish");
}

#[test]
fn the_store_serves_a_repeated_prompt_with_the_local_cache_off() {
    let prompt = (1..=12).collect::<Vec<u32>>();
    let mut core = core(32, Some("memory_store"), false);
    core.add_request(request(0, prompt.clone())).unwrap();
    let (_, cached) = to_the_end(&mut core, 0);
    assert_eq!(cached, 0);

    // A prompt that starts with the same tokens: the store holds its first three blocks and
    // the state at that boundary, so the request starts from twelve tokens read. An identical
    // prompt cannot be served, since its last token is always read again for its logits and
    // the state before it was never kept.
    let longer = prompt.iter().copied().chain(13..=16).collect::<Vec<u32>>();
    core.add_request(request(1, longer.clone())).unwrap();
    let (second, cached) = to_the_end(&mut core, 1);
    assert_eq!(cached, 12);
    core.add_request(request(2, longer)).unwrap();
    let (again, cached) = to_the_end(&mut core, 2);
    assert_eq!(cached, 12);
    assert_eq!(again, second);
}

#[test]
fn the_local_cache_does_the_same_without_a_connector() {
    let prompt = (1..=12).collect::<Vec<u32>>();
    let mut core = core(32, None, true);
    core.add_request(request(0, prompt.clone())).unwrap();
    let (_, cached) = to_the_end(&mut core, 0);
    assert_eq!(cached, 0);
    let longer = prompt.iter().copied().chain(13..=16).collect::<Vec<u32>>();
    core.add_request(request(1, longer.clone())).unwrap();
    let (second, cached) = to_the_end(&mut core, 1);
    assert_eq!(cached, 12);
    core.add_request(request(2, longer)).unwrap();
    let (again, cached) = to_the_end(&mut core, 2);
    assert_eq!(cached, 12);
    assert_eq!(again, second);
}

#[test]
fn without_either_the_repeated_prompt_is_read_again() {
    let prompt = (1..=12).collect::<Vec<u32>>();
    let mut core = core(32, None, false);
    core.add_request(request(0, prompt.clone())).unwrap();
    to_the_end(&mut core, 0);
    core.add_request(request(1, prompt)).unwrap();
    let (_, cached) = to_the_end(&mut core, 1);
    assert_eq!(cached, 0);
}

/// A shared prefix and each request's own tail of four tokens.
fn shared_tails(len: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let base = (1..=len as u32).collect::<Vec<u32>>();
    let tail = |first: u32| (first..first + 4).collect::<Vec<u32>>();
    (
        base.iter().copied().chain(tail(17)).collect(),
        base.iter().copied().chain(tail(21)).collect(),
        base.iter().copied().chain(tail(25)).collect(),
    )
}

#[test]
fn without_the_checkpoint_the_third_request_resumes_from_nothing() {
    let (a, b, c) = shared_tails(12);
    let mut core = shared_core(32, false);
    core.add_request(request(0, a)).unwrap();
    to_the_end(&mut core, 0);
    core.add_request(request(1, b)).unwrap();
    let (_, cached, steps) = to_the_end_counted(&mut core, 1);
    assert_eq!(cached, 0);
    assert_eq!(steps, 2);
    core.add_request(request(2, c)).unwrap();
    let (_, cached, _) = to_the_end_counted(&mut core, 2);
    assert_eq!(cached, 0);
}

fn long_prompt_core(blocks: usize, shared: bool) -> EngineCore {
    prompt_core(blocks, shared, 128)
}

fn prompt_config(blocks: usize, shared: bool, budget: usize) -> Config {
    let mut settings = shared_config(blocks, shared);
    settings.max_num_batched_tokens = Some(budget);
    *settings.memory_limit_bytes.as_mut().unwrap() += ((budget - 16) * 8) as u64;
    settings
}

fn prompt_core(blocks: usize, shared: bool, budget: usize) -> EngineCore {
    let config = prompt_config(blocks, shared, budget)
        .resolve(&MockModel)
        .unwrap();
    assert_eq!(config.cache.num_blocks, blocks);
    EngineCore::new(Box::new(MockModel), config).unwrap()
}

fn long_prompt(prefix: usize, tail: usize, marker: u32) -> Vec<u32> {
    let mut tokens: Vec<_> = (0..prefix).map(|i| (i % 7) as u32).collect();
    tokens.push(marker);
    tokens.resize(prefix + tail, 0);
    tokens
}

#[test]
fn overlapping_prompts_reuse_only_completed_state_even_if_the_first_request_aborts() {
    let prompt = long_prompt(257, 21, 21);
    let mut alone = long_prompt_core(256, false);
    alone.add_request(request(1, prompt.clone())).unwrap();
    let expected = to_the_end(&mut alone, 1).0;

    for abort in [false, true] {
        let settings = Config {
            max_num_batched_tokens: Some(130),
            max_num_seqs: Some(2),
            ..shared_config(256, true)
        };
        let config = settings.resolve(&MockModel).unwrap();
        let mut core = EngineCore::new(Box::new(MockModel), config).unwrap();
        core.add_request(request(0, long_prompt(257, 21, 20)))
            .unwrap();
        core.add_request(request(1, prompt.clone())).unwrap();
        assert!(core.step().unwrap().outputs.is_empty());
        if abort {
            core.abort_requests(&[0]);
        }
        let (tokens, cached) = to_the_end(&mut core, 1);
        assert_eq!(cached, if abort { 128 } else { 256 });
        assert_eq!(tokens, expected);
    }
}

#[test]
fn a_cold_prompt_leaves_one_earlier_boundary_then_the_sibling_learns_the_junction() {
    for (prefix, tail, fallback) in [(512, 30, 384), (493, 40, 384), (430, 26, 256)] {
        let mut core = long_prompt_core(512, true);
        let mut off = long_prompt_core(512, false);
        for (id, expected) in [0, fallback, prefix / 4 * 4].into_iter().enumerate() {
            let prompt = long_prompt(prefix, tail, 20 + id as u32);
            let mut cold = long_prompt_core(512, false);
            cold.add_request(request(0, prompt.clone())).unwrap();
            let (answer, _, cold_steps) = to_the_end_counted(&mut cold, 0);
            // Reuse the request ID to exercise ownership across retirement.
            core.add_request(request(0, prompt.clone())).unwrap();
            let (tokens, cached, steps) = to_the_end_counted(&mut core, 0);
            assert_eq!(cached, expected);
            assert_eq!(tokens, answer);
            if id == 0 {
                assert_eq!(steps, cold_steps);
            }
            off.add_request(request(0, prompt)).unwrap();
            assert_eq!(to_the_end(&mut off, 0), (answer, 0));
        }
    }
}

#[test]
fn a_prompt_that_fits_the_budget_leaves_a_fallback_and_its_latest_state() {
    let mut core = prompt_core(256, true, 425);
    for (id, hit) in [(0, 0), (1, 160), (2, 256), (3, 288)] {
        // At block size four, 290 tokens leave room for a fallback at 160
        // and a final whole block at 288. The last request repeats its sibling.
        let prompt = long_prompt(257, 33, 20 + id.min(2) as u32);
        let mut cold = prompt_core(256, false, 425);
        cold.add_request(request(id, prompt.clone())).unwrap();
        let (expected, _, cold_steps) = to_the_end_counted(&mut cold, id);
        core.add_request(request(id, prompt)).unwrap();
        let (answer, cached, steps) = to_the_end_counted(&mut core, id);
        assert_eq!(cached, hit);
        assert_eq!(answer, expected);
        if id == 0 {
            assert_eq!(steps, cold_steps + 1);
        }
    }
}

#[test]
fn an_early_checkpoint_preserves_the_connectors_last_full_boundary() {
    for connector in [None, Some("memory_store")] {
        let mut settings = prompt_config(80, true, 300);
        settings.kv_connector = connector.map(str::to_owned);
        let mut core =
            EngineCore::new(Box::new(MockModel), settings.resolve(&MockModel).unwrap()).unwrap();
        let prompt = long_prompt(257, 33, 20);
        core.add_request(request(0, prompt.clone())).unwrap();
        let expected = to_the_end(&mut core, 0).0;

        // 75 KV blocks and four live state blocks evict both checkpoints.
        core.add_request(request(1, vec![31; 300])).unwrap();
        to_the_end(&mut core, 1);
        core.add_request(request(2, prompt)).unwrap();
        let (answer, cached) = to_the_end(&mut core, 2);
        assert_eq!(answer, expected);
        assert_eq!(cached, if connector.is_some() { 288 } else { 0 });
    }
}

#[test]
fn a_shorter_sibling_cannot_borrow_state_beyond_its_last_shared_block() {
    let mut core = long_prompt_core(512, true);
    core.add_request(request(1, long_prompt(512, 30, 21)))
        .unwrap();
    to_the_end(&mut core, 1);
    for (id, hit) in [(2, 0), (3, 300)] {
        let prompt = long_prompt(301, 29, 21 + id as u32);
        let mut alone = long_prompt_core(512, false);
        alone.add_request(request(id, prompt.clone())).unwrap();
        core.add_request(request(id, prompt)).unwrap();
        assert_eq!(
            to_the_end(&mut core, id),
            (to_the_end(&mut alone, id).0, hit)
        );
    }
}

#[test]
fn long_prompts_still_fit_when_only_two_live_pages_and_the_prompt_fit() {
    let mut tight = long_prompt_core(140, true);
    for id in 0..3 {
        let prompt = long_prompt(512, 30, 20 + id as u32);
        let mut alone = long_prompt_core(512, false);
        alone.add_request(request(id, prompt.clone())).unwrap();
        tight.add_request(request(id, prompt)).unwrap();
        assert_eq!(to_the_end(&mut tight, id).0, to_the_end(&mut alone, id).0);
    }
}

#[test]
fn a_prompt_stops_at_the_junction_and_shares_its_state_there() {
    let (a, b, c) = shared_tails(12);
    let mut core = shared_core(32, true);
    core.add_request(request(0, a)).unwrap();
    to_the_end(&mut core, 0);

    // The first request left the shared prefix's blocks but no state it can resume from,
    // so the second stops at the junction and keeps the state there: one extra step.
    core.add_request(request(1, b.clone())).unwrap();
    let (tokens, cached, steps) = to_the_end_counted(&mut core, 1);
    assert_eq!(cached, 0);
    assert_eq!(steps, 3);
    let mut alone = shared_core(32, true);
    alone.add_request(request(1, b)).unwrap();
    assert_eq!(to_the_end_counted(&mut alone, 1).0, tokens);

    // The third resumes from the junction, where the second kept the shared state.
    core.add_request(request(2, c.clone())).unwrap();
    let (tokens, cached, _) = to_the_end_counted(&mut core, 2);
    assert_eq!(cached, 12);
    let mut alone = shared_core(32, true);
    alone.add_request(request(2, c)).unwrap();
    assert_eq!(to_the_end_counted(&mut alone, 2).0, tokens);
}

#[test]
fn the_store_can_restore_a_shared_junction_after_local_eviction() {
    let (first, mut second, mut third) = shared_tails(12);
    // Neither suffix reaches another boundary, even after the first sample.
    second.truncate(13);
    third.truncate(13);
    let mut cold = shared_core(16, true);
    cold.add_request(request(0, third.clone())).unwrap();
    let expected = to_the_end(&mut cold, 0).0;

    for connector in [None, Some("memory_store")] {
        let mut config = shared_config(16, true);
        config.kv_connector = connector.map(str::to_owned);
        let mut core =
            EngineCore::new(Box::new(MockModel), config.resolve(&MockModel).unwrap()).unwrap();
        core.add_request(request(0, first.clone())).unwrap();
        to_the_end(&mut core, 0);
        core.add_request(request(1, second.clone())).unwrap();
        assert_eq!(to_the_end(&mut core, 1).1, 0);

        // Eleven KV blocks and two two-block state pages force every checkpoint out.
        core.add_request(request(2, vec![31; 44])).unwrap();
        to_the_end(&mut core, 2);
        core.add_request(request(3, third.clone())).unwrap();
        let (tokens, cached) = to_the_end(&mut core, 3);
        assert_eq!(tokens, expected);
        assert_eq!(cached, if connector.is_some() { 12 } else { 0 });
    }
}

#[test]
fn a_shared_prefix_off_the_block_grid_resumes_at_the_last_boundary_inside_it() {
    let (a, b, c) = shared_tails(13);
    let mut core = shared_core(32, true);
    core.add_request(request(0, a)).unwrap();
    to_the_end(&mut core, 0);
    core.add_request(request(1, b)).unwrap();
    to_the_end_counted(&mut core, 1);
    core.add_request(request(2, c.clone())).unwrap();
    let (tokens, cached, _) = to_the_end_counted(&mut core, 2);
    assert_eq!(cached, 12);
    let mut alone = shared_core(32, true);
    alone.add_request(request(2, c)).unwrap();
    assert_eq!(to_the_end_counted(&mut alone, 2).0, tokens);
}

#[test]
fn enabling_never_reduces_the_reuse_of_a_follow_up_turn() {
    let turn = (1..=16).collect::<Vec<u32>>();
    for on in [false, true] {
        let mut core = shared_core(32, on);
        core.add_request(request(0, turn.clone())).unwrap();
        to_the_end(&mut core, 0);
        let again = turn.iter().copied().chain(21..=24).collect::<Vec<u32>>();
        core.add_request(request(1, again)).unwrap();
        let (_, cached, _) = to_the_end_counted(&mut core, 1);
        assert_eq!(cached, 16);
    }
}

#[test]
fn a_shared_checkpoint_survives_one_eviction_but_yields_to_pool_pressure() {
    // With 16 blocks the first KV copy is evicted but the second is still usable.
    // With 10, the second request needs the checkpoint's blocks for its own decode.
    for (blocks, hit) in [(16, 12), (10, 0)] {
        let (a, b, c) = shared_tails(12);
        let mut core = shared_core(blocks, true);
        for (id, prompt) in [a, b, c].into_iter().enumerate() {
            let mut alone = shared_core(blocks, true);
            alone.add_request(request(0, prompt.clone())).unwrap();
            let expected = to_the_end(&mut alone, 0).0;
            core.add_request(request(id as u64, prompt)).unwrap();
            let (tokens, cached) = to_the_end(&mut core, id as u64);
            assert_eq!(tokens, expected);
            assert_eq!(cached, if id == 2 { hit } else { 0 });
        }
    }
}

#[test]
fn a_loaded_prefix_becomes_local_only_after_a_successful_step() {
    use slm_engine::Rng;
    use slm_engine::engine::kv_connector::Matched;
    use slm_engine::engine::{Batch, Scheduler, Sequence};

    for (prompt, dropped, expected) in [(5, false, 4), (8, false, 8), (8, true, 0)] {
        let cfg = config(24, Some("memory_store"), true)
            .resolve(&MockModel)
            .unwrap();
        let (mut cache, _) =
            KVCacheManager::new(&MockModel.cache_specs(), &cfg.cache, true).unwrap();
        let mut scheduler = Scheduler::new(cfg.scheduler);
        let mut connector = lookup::FirstLookup(Matched::Tokens(4));
        let mut sequences = [Sequence::new(
            0,
            vec![1; prompt],
            SamplingParams::default(),
            Rng::new(0),
        )];
        let mut next = Sequence::new(1, vec![1; 9], SamplingParams::default(), Rng::new(0));
        next.set_block_size(4);
        scheduler.add(0);
        let scheduled = scheduler
            .schedule(&mut sequences, &mut cache, true, &mut connector)
            .unwrap();
        let batch =
            Batch::prepare(&cache, &sequences, &scheduled.num_scheduled_tokens, &cfg, 0).unwrap();
        assert_eq!(cache.get_computed_blocks(&next).1, 0);
        assert_eq!(cache.num_cached(), (0, 0));
        let skipped: &[usize] = if dropped { &[0] } else { &[] };
        Scheduler::update_after_schedule(&mut sequences, batch.entries());
        assert!(
            scheduler
                .schedule(&mut sequences, &mut cache, false, &mut connector)
                .unwrap()
                .num_scheduled_tokens
                .is_empty()
        );
        Scheduler::update_from_output(&mut sequences, batch.entries(), skipped, &mut cache);
        cache.free_sequence(&mut sequences[0]);
        assert_eq!(cache.get_computed_blocks(&next).1, expected);
        if dropped {
            assert_eq!(cache.num_cached(), (0, 0));
        }
    }
}

#[test]
fn a_pending_save_allows_an_unrelated_request_to_run() {
    let mut core = core(32, Some("memory_store"), false);
    let mut first = request(0, vec![1; 4]);
    first.params.max_tokens = 1;
    core.add_request(first).unwrap();
    assert!(core.step().unwrap().outputs[0].finished());

    core.add_request(request(1, vec![1; 5])).unwrap();
    core.add_request(request(2, vec![2])).unwrap();
    let ready = core.step().unwrap().outputs;
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].request_id, 2);
    let resumed = core.step().unwrap().outputs;
    assert!(
        resumed
            .iter()
            .any(|o| o.request_id == 1 && o.num_cached_tokens == 4)
    );
}

#[test]
fn an_unknown_connector_name_is_refused() {
    let config = config(32, Some("no_such_store"), true)
        .resolve(&MockModel)
        .unwrap();
    let error = kv_connector::build(&config)
        .err()
        .expect("the name is not registered");
    assert!(error.to_string().contains("no_such_store"), "{error}");
}

#[test]
fn a_block_round_trips_through_the_cache_bytes() {
    let config = config(16, None, false).resolve(&MockModel).unwrap();
    let (_cache, bytes) =
        KVCacheManager::new(&MockModel.cache_specs(), &config.cache, false).unwrap();
    let mut bytes = bytes;
    let block: Vec<u8> = (0..bytes.bytes_per_block())
        .map(|i| (i * 7 % 251) as u8)
        .collect();
    bytes.write_block(3, &block);
    assert_eq!(bytes.read_block(3), block);
    assert_ne!(bytes.read_block(4), block);
}

#[test]
fn a_store_alone_keeps_state_where_a_chunked_prompt_ends() {
    // Steps of six tokens with blocks of four end off block boundaries unless the scheduler
    // cuts them there, and the store holds the state only at a boundary a step ended on.
    let mut config = config(32, Some("memory_store"), false)
        .resolve(&MockModel)
        .unwrap();
    config.scheduler.max_num_batched_tokens = 6;
    let mut core = EngineCore::new(Box::new(MockModel), config).unwrap();
    let prompt = (1..=10).collect::<Vec<u32>>();
    core.add_request(request(0, prompt.clone())).unwrap();
    let (_, cached) = to_the_end(&mut core, 0);
    assert_eq!(cached, 0);

    let shared = prompt[..8]
        .iter()
        .copied()
        .chain(20..=23)
        .collect::<Vec<u32>>();
    core.add_request(request(1, shared)).unwrap();
    let (_, cached) = to_the_end(&mut core, 1);
    assert_eq!(cached, 8);
}

/// A logger that keeps the messages it receives.
struct Capture(Arc<Mutex<Vec<String>>>);

impl Log for Capture {
    fn enabled(&self, _: &Metadata) -> bool {
        true
    }

    fn log(&self, record: &Record) {
        self.0.lock().unwrap().push(record.args().to_string());
    }

    fn flush(&self) {}
}

#[test]
fn a_step_is_logged_only_at_the_debug_level() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    log::set_boxed_logger(Box::new(Capture(lines.clone()))).unwrap();
    let prompt = (1..=8).collect::<Vec<u32>>();

    log::set_max_level(LevelFilter::Warn);
    let mut core = core(32, None, false);
    core.add_request(request(0, prompt.clone())).unwrap();
    to_the_end(&mut core, 0);
    assert!(lines.lock().unwrap().is_empty(), "{lines:?}");

    let mut config = config(32, None, false).resolve(&MockModel).unwrap();
    config.log_level = LevelFilter::Debug;
    log::set_max_level(LevelFilter::Warn);
    let mut core = EngineCore::new(Box::new(MockModel), config).unwrap();
    core.add_request(request(1, prompt)).unwrap();
    to_the_end(&mut core, 1);
    assert_eq!(log::max_level(), LevelFilter::Debug);
    let lines = lines.lock().unwrap().clone();
    let steps: Vec<&String> = lines
        .iter()
        .filter(|line| line.starts_with("step: "))
        .collect();
    assert!(steps.len() >= 2, "{} step lines: {lines:?}", steps.len());
    assert!(
        steps.iter().all(|line| line.contains(", schedule ")
            && line.contains(" ms, forward ")
            && line.contains(" ms, sample ")),
        "{lines:?}"
    );
    // The summary stat logger adds its startup line at debug level.
    let startup = lines
        .iter()
        .filter(|line| line.starts_with("engine started: "))
        .count();
    assert_eq!(startup, 1, "{lines:?}");
    assert_eq!(steps.len() + startup, lines.len());
}

#[test]
fn connector_replays_partial_and_aligned_suffixes_like_a_cold_run() {
    for suffix in [0, 1, 4] {
        let prompt: Vec<_> = (1..=12 + suffix).collect();
        let mut cold = core(16, None, false);
        cold.add_request(request(0, prompt.clone())).unwrap();
        let expected = to_the_end(&mut cold, 0).0;
        let mut stored = core(16, Some("memory_store"), false);
        stored
            .add_request(request(0, prompt[..12].to_vec()))
            .unwrap();
        to_the_end(&mut stored, 0);
        assert!(stored.has_requests());
        assert!(stored.step_with_batch_queue().unwrap().outputs.is_empty());
        assert!(!stored.has_requests());
        stored.add_request(request(1, prompt)).unwrap();
        let (tokens, hit) = to_the_end(&mut stored, 1);
        assert_eq!(tokens, expected);
        assert_eq!(hit, if suffix == 0 { 0 } else { 12 });
    }
}

#[test]
fn repeated_boundary_publication_returns_capacity_under_pressure() {
    let mut config = config(16, None, true).resolve(&MockModel).unwrap();
    // The prompt and live state use seven blocks. One spare cannot hold a checkpoint.
    config.cache.num_blocks = 8;
    config.scheduler.max_model_len = 16;
    // The junction checkpoint is a separate mechanism; this test is about the boundary a
    // sequence publishes for itself.
    config.cache.enable_mamba_shared_prefix_checkpoint = false;
    let mut core = EngineCore::new(Box::new(MockModel), config).unwrap();
    for id in 0..100 {
        let mut req = request(id, (1..=12).collect());
        req.params.max_tokens = 1;
        core.add_request(req).unwrap();
        let mut outputs = Vec::new();
        for _ in 0..3 {
            outputs.extend(core.step().unwrap().outputs);
        }
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].num_cached_tokens, 0);
        assert!(outputs[0].finished());
        assert!(!core.has_requests());
    }
}

#[test]
fn a_pending_save_owns_its_fragments_until_one_acknowledgement() {
    use slm_engine::engine::kv_connector::BlockKind;
    use slm_engine::engine::kv_connector::BlockRef;
    use slm_engine::engine::kv_connector::Matched;

    let config = config(16, Some("memory_store"), true)
        .resolve(&MockModel)
        .unwrap();
    let (mut scheduler, mut worker) = kv_connector::build(&config).unwrap();
    let (_, mut bytes) =
        KVCacheManager::new(&MockModel.cache_specs(), &config.cache, true).unwrap();
    scheduler.bind_cache_layout(1, 2, 4);
    let mut blocks = vec![
        BlockRef {
            block_id: 2,
            hash: 11,
            kind: BlockKind::KeyValue,
        },
        BlockRef {
            block_id: 6,
            hash: 11,
            kind: BlockKind::State {
                group: 0,
                fragment: 0,
            },
        },
        BlockRef {
            block_id: 3,
            hash: 11,
            kind: BlockKind::State {
                group: 0,
                fragment: 1,
            },
        },
    ];
    for block in &blocks {
        bytes.write_block(block.block_id, &[block.block_id as u8; BLOCK_BYTES]);
    }
    assert!(scheduler.request_finished(1, &blocks));
    assert_eq!(
        scheduler.get_num_new_matched_tokens(2, &[11], 0),
        Matched::Pending
    );
    assert!(scheduler.saves_done(&[1]).is_empty());
    let meta = scheduler.build_connector_meta();
    assert_eq!(meta.saves.len(), 1);
    assert!(scheduler.build_connector_meta().is_empty());
    for _ in 0..100 {
        assert_eq!(
            scheduler.get_num_new_matched_tokens(2, &[11], 0),
            Matched::Pending
        );
    }
    worker.bind_connector_meta(meta);
    let saved = worker.wait_for_save(&bytes).unwrap();
    assert_eq!(saved, [1]);
    assert!(scheduler.has_pending_saves());
    assert_eq!(scheduler.saves_done(&saved), [1]);
    assert!(scheduler.saves_done(&saved).is_empty());
    assert!(!scheduler.has_pending_saves());
    assert_eq!(
        scheduler.get_num_new_matched_tokens(2, &[11], 0),
        Matched::Tokens(4)
    );
    for (block, id) in blocks.iter_mut().zip([5, 1, 9]) {
        block.block_id = id;
    }
    scheduler.schedule_load(2, blocks);
    worker.bind_connector_meta(scheduler.build_connector_meta());
    worker.start_load_kv(&mut bytes).unwrap();
    for (src, dest) in [(2, 5), (6, 1), (3, 9)] {
        assert_eq!(bytes.read_block(src), bytes.read_block(dest));
    }
}

#[test]
fn a_request_id_is_held_until_the_store_acknowledges_or_declines() {
    let mut core = core(16, Some("memory_store"), false);
    core.add_request(request(7, vec![1; 8])).unwrap();
    to_the_end(&mut core, 7);
    assert!(core.add_request(request(7, vec![2])).is_err());
    assert!(core.step().unwrap().outputs.is_empty());
    assert!(!core.has_requests());

    // No full block is offered for these requests, so the store declines immediately.
    for _ in 0..2 {
        core.add_request(request(7, vec![2])).unwrap();
        to_the_end(&mut core, 7);
        assert!(!core.has_requests());
    }
}

#[test]
fn replay_after_odd_and_even_steps_matches_running_alone() {
    for prompt_len in [4, 8] {
        for cache in [true, false] {
            let prompt = (1..=prompt_len).collect::<Vec<u32>>();
            let mut alone = core(16, None, cache);
            alone.add_request(request(1, prompt.clone())).unwrap();
            let expected = to_the_end(&mut alone, 1).0;

            let mut config = config(16, None, cache).resolve(&MockModel).unwrap();
            config.scheduler.max_num_batched_tokens = 8;
            config.scheduler.long_prefill_token_threshold = 4;
            config.cache.num_blocks = 9 + prompt_len as usize / 4;
            config.scheduler.max_model_len = 20 + prompt_len;
            let mut together = EngineCore::new(Box::new(MockModel), config).unwrap();
            let mut first = request(0, vec![0; 5 - prompt_len as usize / 4]);
            first.params.max_tokens = prompt_len / 4 + 1;
            together.add_request(first).unwrap();
            together.add_request(request(1, prompt)).unwrap();
            assert_eq!(to_the_end(&mut together, 1).0, expected);
        }
    }
}

/// Keep a load in flight across two executor steps, then report a failed read.
#[derive(Default)]
struct DelayedLoad {
    polls: usize,
}

impl kv_connector::SchedulerConnector for DelayedLoad {
    fn get_num_new_matched_tokens(
        &mut self,
        id: u64,
        hashes: &[slm_engine::engine::BlockHash],
        _: usize,
    ) -> kv_connector::Matched {
        if matches!(id, 1 | 3) && !hashes.is_empty() {
            kv_connector::Matched::Tokens(4)
        } else {
            kv_connector::Matched::None
        }
    }

    fn load_async(&self) -> bool {
        true
    }

    fn schedule_load(&mut self, id: u64, blocks: Vec<kv_connector::BlockRef>) {
        assert_eq!(id, 1);
        assert_eq!(blocks.len(), 3);
        self.polls = 3;
    }

    fn get_finished(&mut self) -> Vec<kv_connector::LoadResult> {
        if self.polls == 0 {
            return Vec::new();
        }
        self.polls -= 1;
        if self.polls == 0 {
            vec![kv_connector::LoadResult {
                request_id: 1,
                success: false,
            }]
        } else {
            Vec::new()
        }
    }

    fn request_finished(&mut self, _: u64, _: &[kv_connector::BlockRef]) -> bool {
        false
    }
    fn build_connector_meta(&mut self) -> kv_connector::ConnectorMeta {
        Default::default()
    }
    fn saves_done(&mut self, _: &[u64]) -> Vec<u64> {
        Vec::new()
    }
    fn has_pending_saves(&self) -> bool {
        false
    }
}

#[test]
fn an_async_load_yields_the_forward_slot_and_holds_its_blocks_even_on_abort() {
    kv_connector::register("delayed_load", |_| {
        Ok((
            Box::<DelayedLoad>::default(),
            Box::new(kv_connector::NoopConnector),
        ))
    });
    for abort in [false, true] {
        let mut cfg = config(16, Some("delayed_load"), true);
        cfg.max_num_seqs = Some(1);
        let mut engine =
            EngineCore::new(Box::new(MockModel), cfg.resolve(&MockModel).unwrap()).unwrap();
        engine.add_request(request(1, vec![1; 5])).unwrap();
        engine.add_request(request(2, vec![2])).unwrap();
        for step in 0..2 {
            let out = engine.step().unwrap().outputs;
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].request_id, 2);
            if step == 0 && abort {
                engine.abort_requests(&[1]);
            }
            assert!(engine.add_request(request(1, vec![3])).is_err());
            let waiting = if abort { " 0" } else { " 1" };
            assert!(engine.metrics().render().lines().any(|line| {
                line.starts_with("slm:num_requests_waiting{") && line.ends_with(waiting)
            }));
        }
        assert!(engine.has_requests());
        assert!(engine.step().unwrap().outputs.is_empty());
        if abort {
            assert!(!engine.has_requests());
            engine.add_request(request(1, vec![3])).unwrap();
            assert_eq!(to_the_end(&mut engine, 1).1, 0);
        } else {
            let mut cold = core(16, None, false);
            cold.add_request(request(1, vec![1; 5])).unwrap();
            assert_eq!(to_the_end(&mut engine, 1), to_the_end(&mut cold, 1));
            // Five queried tokens plus one, even after the failed read and retry.
            assert!(engine.metrics().render().lines().any(|line| {
                line.starts_with("slm:prefix_cache_queries{") && line.ends_with(" 6")
            }));
        }
        assert!(!engine.has_requests());
    }
}

fn ssd_config(dir: &tempfile::TempDir, ram: usize, disk: usize, local: bool) -> Config {
    let mut cfg = config(ram + 32, None, local);
    cfg.local_ssd = Some(slm_engine::LocalSsdConfig {
        directory: dir.path().into(),
        capacity_bytes: (disk * BLOCK_BYTES) as u64,
    });
    cfg
}

fn drain(core: &mut EngineCore) {
    let start = std::time::Instant::now();
    while core.has_requests() {
        assert!(start.elapsed().as_secs() < 5, "connector did not drain");
        assert!(core.step().unwrap().outputs.is_empty());
    }
}

#[test]
fn ssd_replays_a_prefix_larger_than_the_transfer_window_and_starts_cold_on_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let config = ssd_config(&dir, 64, 40, false).resolve(&MockModel).unwrap();
    assert_eq!(config.cache.num_blocks, 64);
    assert_eq!(config.kv_connector.as_deref(), Some("local_ssd"));
    let mut cold = core(64, None, false);
    cold.add_request(request(0, vec![7; 125])).unwrap();
    let expected = to_the_end(&mut cold, 0).0;
    for _ in 0..2 {
        let mut engine = EngineCore::new(Box::new(MockModel), config.clone()).unwrap();
        engine.add_request(request(1, vec![7; 124])).unwrap();
        assert_eq!(to_the_end(&mut engine, 1).1, 0);
        assert!(engine.has_requests());
        engine.add_request(request(2, vec![7; 125])).unwrap();
        let (tokens, hits) = to_the_end(&mut engine, 2);
        assert_eq!(tokens, expected);
        assert_eq!(hits, 124);
        drain(&mut engine);
    }
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

#[test]
fn ssd_recovers_a_prefix_after_ram_eviction_and_skips_an_oversized_save() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = ssd_config(&dir, 16, 5, true).resolve(&MockModel).unwrap();
    let mut engine = EngineCore::new(Box::new(MockModel), cfg).unwrap();
    engine.add_request(request(1, vec![3; 12])).unwrap();
    to_the_end(&mut engine, 1);
    drain(&mut engine);
    engine.add_request(request(2, vec![9; 44])).unwrap();
    to_the_end(&mut engine, 2);
    assert!(!engine.has_requests());
    engine.add_request(request(3, vec![3; 13])).unwrap();
    let (tokens, hits) = to_the_end(&mut engine, 3);
    assert_eq!(hits, 12);
    let mut cold = core(16, None, false);
    cold.add_request(request(4, vec![3; 13])).unwrap();
    assert_eq!(tokens, to_the_end(&mut cold, 4).0);
    drain(&mut engine);
}

#[test]
fn ssd_requires_a_directory_a_complete_boundary_and_room_for_staging() {
    let dir = tempfile::tempdir().unwrap();
    for capacity in [0, 2 * BLOCK_BYTES as u64, u64::MAX] {
        let mut cfg = ssd_config(&dir, 16, 5, false);
        cfg.local_ssd.as_mut().unwrap().capacity_bytes = capacity;
        assert!(cfg.resolve(&MockModel).is_err());
    }
    let mut cfg = ssd_config(&dir, 16, 5, false);
    cfg.kv_connector = Some("memory_store".into());
    assert!(cfg.resolve(&MockModel).is_err());
    assert!(
        config(32, Some("local_ssd"), true)
            .resolve(&MockModel)
            .is_err()
    );
    assert!(ssd_config(&dir, 1, 5, false).resolve(&MockModel).is_err());
    cfg.kv_connector = None;
    cfg.local_ssd.as_mut().unwrap().directory.push("absent");
    assert!(EngineCore::new(Box::new(MockModel), cfg.resolve(&MockModel).unwrap()).is_err());
}

#[test]
fn threaded_ssd_reuse_and_shutdown_under_pool_pressure() {
    use std::collections::HashMap;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let cfg = ssd_config(&dir, 28, 22, false).resolve(&MockModel).unwrap();
    let (client, outputs, thread) = EngineCore::start(Box::new(MockModel), cfg).unwrap();
    let mut expected = HashMap::new();
    let mut cold = core(28, None, false);
    let receive = |outstanding: &mut HashMap<u64, Vec<u32>>| {
        let mut hits = 0;
        while !outstanding.is_empty() {
            let step = outputs
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap();
            for out in step.outputs {
                hits += out.num_cached_tokens;
                let tokens = outstanding.get_mut(&out.request_id).unwrap();
                for token in &out.new_token_ids {
                    assert_eq!(tokens.remove(0), *token);
                }
                if out.finished() {
                    assert!(tokens.is_empty());
                    outstanding.remove(&out.request_id);
                }
            }
        }
        hits
    };
    for round in 0..8 {
        for seed in 1..=4 {
            let id = round * 4 + seed - 1;
            let prompt = vec![seed as u32; 13];
            cold.add_request(request(id, prompt.clone())).unwrap();
            expected.insert(id, to_the_end(&mut cold, id).0);
            client.add_request(request(id, prompt)).unwrap();
        }
        let hits = receive(&mut expected);
        assert_eq!(hits, if round == 0 { 0 } else { 48 });
    }
    client.add_request(request(1000, vec![9; 20])).unwrap();
    drop(client);
    assert!(thread.join().unwrap().is_ok());
    assert!(outputs.try_iter().any(|o| {
        o.unwrap()
            .outputs
            .iter()
            .any(|o| o.request_id == 1000 && o.finished())
    }));
}

#[test]
fn concurrent_follow_ups_wait_for_one_import_and_leave_other_rows_runnable() {
    use slm_engine::Rng;
    use slm_engine::engine::{Scheduler, Sequence};

    let cfg = config(32, None, true).resolve(&MockModel).unwrap();
    let (mut cache, _) = KVCacheManager::new(&MockModel.cache_specs(), &cfg.cache, true).unwrap();
    let mut scheduler = Scheduler::new(cfg.scheduler);
    let mut connector = DelayedLoad::default();
    let mut sequences =
        [1, 3, 2].map(|id| Sequence::new(id, vec![1; 5], SamplingParams::default(), Rng::new(0)));
    for i in 0..3 {
        scheduler.add(i);
    }
    let step = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut connector)
        .unwrap();
    assert_eq!(step.num_scheduled_tokens, [(2, 4)]);
    assert_eq!(sequences[0].num_computed_tokens, 4);
    assert_eq!(sequences[1].num_computed_tokens, 0);
}

#[test]
fn ssd_saves_only_at_normal_finish_and_counts_only_confirmed_decoded_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = ssd_config(&dir, 16, 12, false).resolve(&MockModel).unwrap();
    let mut engine = EngineCore::new(Box::new(MockModel), cfg).unwrap();
    engine.add_request(request(1, vec![6; 4])).unwrap();
    assert!(!engine.step().unwrap().outputs[0].finished());
    engine.abort_requests(&[1]);
    assert!(!engine.has_requests());

    // The first sample completes the second block and the next forward reads it.
    let mut prompt = vec![6; 7];
    engine.add_request(request(2, prompt.clone())).unwrap();
    let (tokens, hit) = to_the_end(&mut engine, 2);
    assert_eq!(hit, 0);
    assert!(engine.has_requests());
    prompt.extend(tokens);
    engine.add_request(request(3, prompt.clone())).unwrap();
    let (generated, hit) = to_the_end(&mut engine, 3);
    assert_eq!(hit, 8);
    let mut cold = core(16, None, false);
    cold.add_request(request(3, prompt)).unwrap();
    assert_eq!(generated, to_the_end(&mut cold, 3).0);
    drain(&mut engine);

    // A sample that terminates generation has no KV yet.
    let mut last = request(4, vec![5; 3]);
    last.params.max_tokens = 1;
    engine.add_request(last).unwrap();
    assert!(engine.step().unwrap().outputs[0].finished());
    assert!(!engine.has_requests());
}

#[test]
fn a_pending_save_releases_both_live_pages_and_the_partial_tail_before_the_next_forward() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = ssd_config(&dir, 14, 12, false).resolve(&MockModel).unwrap();
    let mut engine = EngineCore::new(Box::new(MockModel), cfg).unwrap();
    // Seven KV blocks and the two-block checkpoint stay pinned for the save.
    engine.add_request(request(1, vec![1; 29])).unwrap();
    to_the_end(&mut engine, 1);
    assert!(engine.has_requests());
    // Four blocks of live state and a new KV block fit only after release.
    engine.add_request(request(2, vec![2])).unwrap();
    let step = engine.step().unwrap();
    assert_eq!(step.outputs[0].request_id, 2);
    assert!(engine.step().unwrap().outputs[0].finished());
    drain(&mut engine);
}
