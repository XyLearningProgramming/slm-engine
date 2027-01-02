#[path = "common/lookup.rs"]
mod lookup;

/// The connector that does nothing, for tests of the scheduler alone.
static NOOP: std::sync::Mutex<slm_engine::engine::kv_connector::NoopConnector> =
    std::sync::Mutex::new(slm_engine::engine::kv_connector::NoopConnector);
use slm_engine::config::CacheConfig;
use slm_engine::config::SchedulerConfig;
use slm_engine::engine::BatchEntry;
use slm_engine::engine::KVCacheManager;
use slm_engine::engine::Scheduler;
use slm_engine::engine::Sequence;
use slm_engine::engine::SequenceStatus;
use slm_engine::engine::kv_connector::Matched;
use slm_engine::kernels::CacheFormat;
use slm_engine::sampling::SamplingParams;

/// Two attention layers with one key/value head of size 2: a block of 64 bytes holds four
/// tokens of key/value rows, so `num_blocks` blocks serve `4 * num_blocks` tokens.
fn new_cache(num_blocks: usize) -> KVCacheManager {
    new_cache_with(num_blocks, false)
}

fn new_cache_with(num_blocks: usize, caching: bool) -> KVCacheManager {
    new_cache_for(num_blocks, caching, false)
}

fn new_cache_for(num_blocks: usize, caching: bool, store: bool) -> KVCacheManager {
    KVCacheManager::new(
        &[slm_engine::engine::CacheSpec::FullAttention {
            layers: 2,
            kv_heads: 1,
            head_dim: 2,
        }],
        &CacheConfig {
            bytes_per_block: 64,
            block_size: 4,
            kv_cache_dtype: CacheFormat::F16,
            num_blocks,
            enable_prefix_caching: caching,
            enable_mamba_shared_prefix_checkpoint: false,
        },
        store,
    )
    .unwrap()
    .0
}

/// A hybrid cache with one recurrent group whose state page spans two blocks.
fn new_hybrid_cache(num_blocks: usize, shared_prefix_checkpoint: bool) -> KVCacheManager {
    KVCacheManager::new(
        &[
            slm_engine::engine::CacheSpec::FullAttention {
                layers: 2,
                kv_heads: 1,
                head_dim: 2,
            },
            slm_engine::engine::CacheSpec::RecurrentState {
                layers: 1,
                bytes_per_sequence: 100,
            },
        ],
        &CacheConfig {
            bytes_per_block: 64,
            block_size: 4,
            kv_cache_dtype: CacheFormat::F16,
            num_blocks,
            enable_prefix_caching: true,
            enable_mamba_shared_prefix_checkpoint: shared_prefix_checkpoint,
        },
        false,
    )
    .unwrap()
    .0
}

fn new_scheduler(max_num_batched_tokens: usize, max_num_seqs: usize) -> Scheduler {
    Scheduler::new(SchedulerConfig {
        max_model_len: 1024,
        max_num_batched_tokens,
        max_num_seqs,
        long_prefill_token_threshold: 8,
    })
}

fn sequence(id: u64, prompt_tokens: usize) -> Sequence {
    Sequence::new(
        id,
        vec![1; prompt_tokens],
        SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
        slm_engine::sampling::Rng::new(0),
    )
}

fn scheduled(output: &slm_engine::engine::SchedulerOutput) -> Vec<(usize, usize)> {
    output.num_scheduled_tokens.clone()
}

fn advance(
    sequences: &mut [Sequence],
    cache: &mut KVCacheManager,
    output: &slm_engine::engine::SchedulerOutput,
) {
    let entries: Vec<_> = output
        .num_scheduled_tokens
        .iter()
        .map(|&(index, count)| BatchEntry::new(index, count, &sequences[index]))
        .collect();
    Scheduler::update_after_schedule(sequences, &entries);
    Scheduler::update_from_output(sequences, &entries, &[], cache);
}

#[test]
fn running_sequences_come_first_within_the_budget() {
    let mut sequences = [sequence(0, 6), sequence(1, 3)];
    let mut scheduler = new_scheduler(4, 4);
    let mut cache = new_cache(4);
    scheduler.add(0);
    scheduler.add(1);
    // The first prompt is read in chunks of the budget; the second waits for the budget.
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 4)]);
    assert_eq!(sequences[1].status, SequenceStatus::Waiting);
    advance(&mut sequences, &mut cache, &output);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 2), (1, 2)]);
    assert_eq!(sequences[1].status, SequenceStatus::Running);
    advance(&mut sequences, &mut cache, &output);
    // The first sequence has sampled a token since, which this step reads.
    sequences[0].push(9);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 1), (1, 1)]);
    advance(&mut sequences, &mut cache, &output);
    assert_eq!(sequences[0].num_computed_tokens, 7);
    assert_eq!(sequences[1].num_computed_tokens, 3);
}

#[test]
fn a_long_prompt_is_capped_only_while_another_sequence_runs() {
    let mut sequences = [sequence(0, 3), sequence(1, 20)];
    let mut scheduler = new_scheduler(64, 4);
    let mut cache = new_cache(7);
    scheduler.add(0);
    // Alone, the first prompt is read whole.
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 3)]);
    advance(&mut sequences, &mut cache, &output);
    sequences[0].push(9);
    // While the first sequence decodes, the long prompt is read eight tokens at a time.
    scheduler.add(1);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 1), (1, 8)]);
    advance(&mut sequences, &mut cache, &output);
    // The first sequence reads the token it sampled, and the long prompt stays capped.
    sequences[0].push(9);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 1), (1, 8)]);
    advance(&mut sequences, &mut cache, &output);
    assert_eq!(sequences[1].num_computed_tokens, 16);
}

#[test]
fn a_waiting_sequence_waits_for_the_running_limit_and_for_blocks() {
    let mut sequences = [sequence(0, 4), sequence(1, 4)];
    let mut scheduler = new_scheduler(64, 1);
    let mut cache = new_cache(4);
    scheduler.add(0);
    scheduler.add(1);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 4)]);
    advance(&mut sequences, &mut cache, &output);
    sequences[0].push(9);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 1)]);
    assert_eq!(sequences[1].status, SequenceStatus::Waiting);
    scheduler.remove(0);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(1, 4)]);

    // Two blocks hold 24 tokens; a 25-token prompt does not fit and is not admitted.
    let mut sequences = [sequence(2, 25)];
    let mut scheduler = new_scheduler(64, 4);
    let mut cache = new_cache(2);
    scheduler.add(0);
    assert!(
        scheduler
            .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
            .unwrap()
            .num_scheduled_tokens
            .is_empty()
    );
    assert_eq!(sequences[0].status, SequenceStatus::Waiting);
    assert!(!scheduler.is_idle());
}

#[test]
fn the_newest_running_sequence_is_preempted_when_blocks_run_out() {
    let mut sequences = [sequence(0, 12), sequence(1, 12)];
    let mut scheduler = new_scheduler(64, 4);
    let mut cache = new_cache(6);
    scheduler.add(0);
    scheduler.add(1);
    // Both prompts fit: the first is read whole, the second eight tokens at a time because it
    // shares the step.
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 12), (1, 8)]);
    advance(&mut sequences, &mut cache, &output);
    // The first sequence's next token needs a fourth block; the second gives up its blocks.
    sequences[0].push(9);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(output.num_scheduled_tokens, [(0, 1)]);
    assert_eq!(output.preempted, [1]);
    assert_eq!(sequences[1].status, SequenceStatus::Preempted);
    assert_eq!(sequences[1].num_computed_tokens, 0);
    advance(&mut sequences, &mut cache, &output);
    assert_eq!(sequences[0].num_computed_tokens, 13);
    // The preempted sequence is computed again from its first token once the finished
    // sequence's block is released, as the engine does when a request finishes.
    scheduler.remove(0);
    cache.free_sequence(&mut sequences[0]);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(1, 12)]);
    advance(&mut sequences, &mut cache, &output);
    assert_eq!(sequences[1].num_computed_tokens, 12);
    assert_eq!(sequences[1].status, SequenceStatus::Running);
}

#[test]
fn attention_only_prefill_can_cross_block_boundaries() {
    for (local, store) in [(true, false), (false, true)] {
        let mut sequences = [sequence(0, 20)];
        let mut scheduler = new_scheduler(64, 4);
        let mut cache = new_cache_for(5, local, store);
        scheduler.add(0);
        let output = scheduler
            .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
            .unwrap();
        assert_eq!(scheduled(&output), [(0, 20)]);
        assert!(!cache.keeps_boundary_state());
    }
}

#[test]
fn preempting_a_later_row_keeps_the_first_row_once() {
    let mut sequences = [sequence(0, 3), sequence(1, 4)];
    let mut scheduler = new_scheduler(8, 2);
    let mut cache = new_cache(2);
    scheduler.add(0);
    scheduler.add(1);
    let mut connector = slm_engine::engine::kv_connector::NoopConnector;
    let first = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut connector)
        .unwrap();
    advance(&mut sequences, &mut cache, &first);
    for seq in &mut sequences {
        seq.push(1);
    }
    let next = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut connector)
        .unwrap();
    assert_eq!(next.preempted, [1]);
    assert_eq!(scheduled(&next), [(0, 1)]);
}

#[test]
fn zero_prefill_threshold_is_uncapped() {
    let mut scheduler = Scheduler::new(SchedulerConfig {
        max_model_len: 16,
        max_num_batched_tokens: 4,
        max_num_seqs: 2,
        long_prefill_token_threshold: 0,
    });
    let mut sequences = [sequence(0, 1), sequence(1, 3)];
    scheduler.add(0);
    scheduler.add(1);
    let output = scheduler
        .schedule(
            &mut sequences,
            &mut new_cache(2),
            true,
            &mut *NOOP.lock().unwrap(),
        )
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 1), (1, 3)]);
}

#[test]
fn a_prompt_chunk_stops_at_the_shared_prefix_junction() {
    // The first chunk of eight tokens leaves the next to start at 8; a probe that found a
    // junction at 12 then ends the next chunk exactly there instead of reading to 16.
    let mut sequences = [sequence(0, 20)];
    let mut scheduler = new_scheduler(8, 4);
    let mut cache = new_hybrid_cache(16, true);
    scheduler.add(0);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 8)]);
    advance(&mut sequences, &mut cache, &output);
    sequences[0].shared_prefix_boundary = 12;
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 4)]);
    advance(&mut sequences, &mut cache, &output);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 8)]);

    // With the checkpoint off the same junction does not stop the chunk.
    let mut sequences = [sequence(0, 20)];
    let mut scheduler = new_scheduler(8, 4);
    let mut cache = new_hybrid_cache(16, false);
    scheduler.add(0);
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 8)]);
    advance(&mut sequences, &mut cache, &output);
    sequences[0].shared_prefix_boundary = 12;
    let output = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&output), [(0, 8)]);
}

#[test]
fn an_invalid_connector_prefix_length_is_refused() {
    // Three tokens is not a whole block; twelve is beyond what a 12-token prompt can reuse.
    for matched in [Matched::Tokens(3), Matched::Tokens(12)] {
        let mut sequences = [sequence(0, 12)];
        let mut scheduler = new_scheduler(64, 4);
        let mut cache = new_cache(4);
        scheduler.add(0);
        let error = scheduler
            .schedule(
                &mut sequences,
                &mut cache,
                true,
                &mut lookup::FirstLookup(matched),
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid connector prefix length"),
            "{error}"
        );
    }
}

#[test]
fn a_cold_sibling_waits_without_reserving_blocks_or_blocking_unrelated_work() {
    let other = Sequence::new(
        2,
        vec![3; 8],
        SamplingParams::default(),
        slm_engine::sampling::Rng::new(0),
    );
    let mut sequences = [sequence(0, 224), sequence(1, 193), other];
    let mut scheduler = new_scheduler(228, 4);
    let mut cache = new_hybrid_cache(80, true);
    for index in 0..3 {
        scheduler.add(index);
    }
    let first = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&first), [(0, 192), (2, 8)]);
    assert_eq!(first.prefix_cache_queries, 232);
    assert_eq!(first.prefix_cache_hits, 0);
    assert_eq!(sequences[1].status, SequenceStatus::Waiting);
    assert_eq!(scheduler.num_waiting(&sequences), 1);
    advance(&mut sequences, &mut cache, &first);
    let next = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&next), [(0, 8), (1, 1)]);
    assert_eq!(next.prefix_cache_queries, 193);
    assert_eq!(next.prefix_cache_hits, 192);
    assert_eq!(sequences[1].num_computed_tokens, 192);
}

#[test]
fn lookahead_only_reuses_a_confirmed_boundary_and_replays_the_final_block() {
    let mut sequences = [sequence(0, 256), sequence(1, 256)];
    let mut scheduler = new_scheduler(130, 2);
    let mut cache = new_hybrid_cache(160, true);
    scheduler.add(0);
    let first = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&first), [(0, 128)]);
    let first = [BatchEntry::new(0, 128, &sequences[0])];
    Scheduler::update_after_schedule(&mut sequences, &first);
    scheduler.add(1);
    let second = scheduler
        .schedule(
            &mut sequences,
            &mut cache,
            false,
            &mut *NOOP.lock().unwrap(),
        )
        .unwrap();
    assert_eq!(scheduled(&second), [(0, 124)]);
    let second = [BatchEntry::new(0, 124, &sequences[0])];
    Scheduler::update_after_schedule(&mut sequences, &second);
    Scheduler::update_from_output(&mut sequences, &first, &[], &mut cache);
    let third = scheduler
        .schedule(
            &mut sequences,
            &mut cache,
            false,
            &mut *NOOP.lock().unwrap(),
        )
        .unwrap();
    assert_eq!(scheduled(&third), [(0, 4)]);
    assert_eq!(sequences[1].num_computed_tokens, 0);
    let third = [BatchEntry::new(0, 4, &sequences[0])];
    Scheduler::update_after_schedule(&mut sequences, &third);
    Scheduler::update_from_output(&mut sequences, &second, &[], &mut cache);
    let next = scheduler
        .schedule(
            &mut sequences,
            &mut cache,
            false,
            &mut *NOOP.lock().unwrap(),
        )
        .unwrap();
    assert_eq!(scheduled(&next), [(0, 1), (1, 4)]);
    assert_eq!(next.prefix_cache_hits, 252);
}

#[test]
fn early_checkpoint_needs_a_useful_prefix_a_private_tail_and_spare_state() {
    // 290 tokens need 73 KV blocks and four live state blocks. Retaining
    // the earlier state needs another two when a live page is overwritten.
    for (length, blocks, enabled, expected) in [
        (255, 100, true, 252),
        (256, 100, true, 128),
        (290, 79, true, 160),
        (290, 78, true, 288),
        (290, 100, false, 288),
    ] {
        let mut scheduler = new_scheduler(425, 1);
        let mut cache = new_hybrid_cache(blocks, enabled);
        let mut sequences = [sequence(0, length)];
        scheduler.add(0);
        let first = scheduler
            .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
            .unwrap();
        assert_eq!(scheduled(&first), [(0, expected)]);
    }
}

#[test]
fn a_known_overlapping_prefix_takes_priority_over_an_early_checkpoint() {
    let mut sequences = [sequence(0, 290), sequence(1, 257)];
    let mut scheduler = new_scheduler(425, 2);
    let mut cache = new_hybrid_cache(200, true);
    scheduler.add(0);
    scheduler.add(1);
    let first = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&first), [(0, 256)]);
    assert_eq!(sequences[0].shared_prefix_boundary, 256);
}

#[test]
fn short_or_disabled_prefixes_and_submitted_chunks_are_left_alone() {
    for (length, enabled) in [(128, true), (196, false)] {
        let mut sequences = [sequence(0, length), sequence(1, length)];
        let mut scheduler = new_scheduler(256, 2);
        let mut cache = new_hybrid_cache(160, enabled);
        scheduler.add(0);
        scheduler.add(1);
        let output = scheduler
            .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
            .unwrap();
        assert_eq!(scheduled(&output), [(0, length), (1, 8)]);
    }
    let mut sequences = [sequence(0, 224), sequence(1, 192)];
    let mut scheduler = new_scheduler(256, 2);
    let mut cache = new_hybrid_cache(160, true);
    scheduler.add(0);
    let first = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    assert_eq!(scheduled(&first), [(0, 224)]);
    let entry = BatchEntry::new(0, 224, &sequences[0]);
    Scheduler::update_after_schedule(&mut sequences, &[entry]);
    scheduler.add(1);
    let next = scheduler
        .schedule(
            &mut sequences,
            &mut cache,
            false,
            &mut *NOOP.lock().unwrap(),
        )
        .unwrap();
    assert_eq!(scheduled(&next), [(0, 1), (1, 8)]);
    assert_eq!(sequences[0].shared_prefix_boundary, 0);
}

#[test]
fn a_connector_hit_takes_priority_over_an_overlapping_prompt() {
    let mut sequences = [sequence(0, 320), sequence(1, 320)];
    let mut scheduler = new_scheduler(130, 2);
    let mut cache = new_hybrid_cache(200, true);
    scheduler.add(0);
    let first = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut *NOOP.lock().unwrap())
        .unwrap();
    advance(&mut sequences, &mut cache, &first);
    scheduler.add(1);
    let mut connector = lookup::FirstLookup(Matched::Tokens(160));
    let next = scheduler
        .schedule(&mut sequences, &mut cache, true, &mut connector)
        .unwrap();
    assert_eq!(scheduled(&next), [(0, 128), (1, 2)]);
    assert_eq!(sequences[0].shared_prefix_boundary, 0);
    assert_eq!(sequences[1].num_computed_tokens, 288);
}
