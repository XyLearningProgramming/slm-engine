use crate::config::SchedulerConfig;
use crate::engine::kv_connector::{BlockKind, BlockRef, Matched, SchedulerConnector};
use crate::engine::{BlockTable, KVCacheManager, StateBlocks, StatePage};

/// Steps of one sequence that may be prepared at once: one running and one waiting for it.
const MAX_STEPS_IN_FLIGHT: usize = 2;
use crate::engine::sequence::{Sequence, SequenceStatus};
use crate::error::Result;
use std::collections::VecDeque;

/// What one step reads: for each scheduled sequence, its index among the engine's sequences
/// and how many tokens it reads.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SchedulerOutput {
    pub num_scheduled_tokens: Vec<(usize, usize)>,
    /// The sequences put back to waiting in this step because blocks ran out.
    pub preempted: Vec<usize>,
    /// State pages handed out in this step, which start at zero.
    pub fresh_pages: Vec<StatePage>,
}

/// Orders sequences over steps, as the vLLM v1 scheduler does: running sequences come first in
/// arrival order, then waiting ones are admitted, all within a step's token budget.
pub struct Scheduler {
    config: SchedulerConfig,
    waiting: VecDeque<usize>,
    running: Vec<usize>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            waiting: VecDeque::new(),
            running: Vec::new(),
        }
    }

    pub fn add(&mut self, index: usize) {
        self.waiting.push_back(index);
    }

    /// Takes a sequence out of both queues, for example when it finished.
    pub fn remove(&mut self, index: usize) {
        self.waiting.retain(|&i| i != index);
        self.running.retain(|&i| i != index);
    }

    /// Whether no sequence is waiting or running.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    /// Schedules one step: running sequences come first in arrival order, then waiting ones
    /// are admitted, all within the token budget. A running sequence reads the tokens no step
    /// has read yet, or, when every token it holds is already in a step, one token that the
    /// step before it samples, as vLLM v1 schedules a decoding request ahead with a
    /// placeholder token; a sequence has at most two steps in flight and never a step past
    /// its length. When `may_preempt` is clear, a sequence that cannot get a block waits for
    /// a step in flight to return instead of taking blocks from another, since the blocks a
    /// step is still reading cannot be freed.
    pub fn schedule(
        &mut self,
        sequences: &mut [Sequence],
        cache: &mut KVCacheManager,
        may_preempt: bool,
        connector: &mut dyn SchedulerConnector,
    ) -> Result<SchedulerOutput> {
        let mut output = SchedulerOutput::default();
        let mut budget = self.config.max_num_batched_tokens;
        let threshold = self.config.long_prefill_token_threshold;
        let max_model_len = self.config.max_model_len as usize;

        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let index = self.running[i];
            let sequence = &sequences[index];
            let computed = sequence.num_computed_tokens;
            let start = computed + sequence.tokens_ahead;
            let unscheduled = sequence.tokens() - start;
            let mut count = unscheduled.min(budget);
            if count == 0
                && sequence.in_flight < MAX_STEPS_IN_FLIGHT
                && sequence.output_len() + sequence.sampling_in_flight
                    < sequence.params.max_tokens as usize
                && start < max_model_len
            {
                count = 1;
            }
            let prefilling = start < sequence.num_prompt_tokens();
            if prefilling && self.running.len() > 1 {
                count = count.min(threshold);
            }
            let block_size = cache.block_size();
            if prefilling && cache.enable_prefix_caching() {
                // A chunk ends at a block boundary, so the state there is kept whole.
                let boundary = (start / block_size + 1) * block_size;
                count = count.min(boundary - start);
            }
            let sequence = &mut sequences[index];
            if cache
                .allocate_slots(&mut sequence.blocks, start, count)
                .is_err()
            {
                if !may_preempt {
                    break;
                }
                // The newest running sequence gives up its blocks; this may be the one that
                // needed them. Start over, since the freed blocks serve earlier sequences first.
                let victim = self.running[self.running.len() - 1];
                self.preempt(victim, sequences, cache);
                output.preempted.push(victim);
                i = 0;
                continue;
            }
            if count > 0 {
                output.num_scheduled_tokens.push((index, count));
                budget -= count;
            }
            i += 1;
        }

        while budget > 0 && self.running.len() < self.config.max_num_seqs {
            let Some(&index) = self.waiting.front() else {
                break;
            };
            let mut remaining = sequences[index].tokens() - sequences[index].num_computed_tokens;
            if remaining == 0 {
                remaining = 1;
            }
            let mut count = remaining.min(budget);
            if !self.running.is_empty() {
                count = count.min(threshold);
            }
            let block_size = cache.block_size();
            if cache.enable_prefix_caching() && remaining > 1 {
                let boundary = (sequences[index].num_computed_tokens / block_size + 1) * block_size;
                count = count.min(boundary.max(1) - sequences[index].num_computed_tokens);
            }
            let local_hit = cache.enable_prefix_caching();
            if local_hit {
                output
                    .fresh_pages
                    .extend(cache.get_computed_blocks(&mut sequences[index]));
            }
            // The connector's store may hold more of the prefix than the local cache does.
            let sequence = &mut sequences[index];
            let matched =
                connector.get_num_new_matched_tokens(sequence.request_id, sequence.block_hashes());
            // A request whose tokens are being stored waits for the batch that stores them, and
            // with it the requests behind, since the queue is in arrival order.
            if matched == Matched::Pending {
                break;
            }
            if let Matched::Tokens(external) = matched
                && external > sequence.num_computed_tokens
            {
                output
                    .fresh_pages
                    .extend(admit_from_connector(cache, sequence, external));
                connector.schedule_load(sequence.request_id, external_blocks(sequence));
            }
            if local_hit || sequences[index].num_cached_tokens > 0 {
                remaining = sequences[index].tokens() - sequences[index].num_computed_tokens;
                count = count.min(remaining.max(1));
            }
            // A waiting sequence is admitted only if the pool can hold its whole prompt, which
            // it then reserves, so it is not stopped halfway for lack of blocks.
            let state_groups = cache.state_groups();
            let sequence = &mut sequences[index];
            sequence.state.resize(state_groups, StateBlocks::default());
            let fresh = cache.allocate_states(&mut sequence.state);
            let holds_pages = fresh.is_ok();
            output.fresh_pages.extend(fresh.unwrap_or_default());
            let fits = cache.has_slots_for(
                sequence.blocks.len(),
                sequence.num_computed_tokens,
                remaining,
            ) && holds_pages;
            let admitted = fits
                && cache
                    .allocate_slots(
                        &mut sequence.blocks,
                        sequence.num_computed_tokens,
                        remaining,
                    )
                    .is_ok();
            if !admitted {
                cache.free_state(&mut sequence.state);
                break;
            }
            self.waiting.pop_front();
            self.running.push(index);
            sequences[index].status = SequenceStatus::Running;
            output.num_scheduled_tokens.push((index, count));
            budget -= count;
        }
        Ok(output)
    }

    /// Frees a sequence's blocks and puts it back at the head of the waiting queue; it is
    /// computed again when it is admitted next.
    fn preempt(&mut self, index: usize, sequences: &mut [Sequence], cache: &mut KVCacheManager) {
        sequences[index].status = SequenceStatus::Preempted;
        cache.free_sequence(&mut sequences[index]);
        self.running.retain(|&i| i != index);
        self.waiting.push_front(index);
    }
}

/// Starts a sequence from the connector's store: it holds the first `external` tokens, so the
/// sequence takes local blocks for their key/value rows and fresh state pages, all of which
/// the executor fills from the store, and counts them as read. Returns the fresh state pages
/// handed out, which the runner zeroes before the load overwrites the ones it fills.
fn admit_from_connector(
    cache: &mut KVCacheManager,
    sequence: &mut Sequence,
    external: usize,
) -> Vec<StatePage> {
    let block_size = cache.block_size();
    let blocks = external / block_size;
    sequence
        .state
        .resize(cache.state_groups(), StateBlocks::default());
    let fresh = match cache.allocate_states(&mut sequence.state) {
        Ok(fresh) => fresh,
        Err(_) => {
            cache.free_state(&mut sequence.state);
            return Vec::new();
        }
    };
    let mut table: BlockTable = Vec::with_capacity(blocks);
    if cache.allocate_slots(&mut table, 0, external).is_err() {
        cache.free_state(&mut sequence.state);
        cache.free(&table);
        return Vec::new();
    }
    sequence.blocks = table;
    sequence.num_computed_tokens = external;
    sequence.num_cached_tokens = external;
    fresh
}

/// The blocks the executor fills from the store for a sequence admitted from it: the
/// key/value blocks of the tokens the store holds and, at their last boundary, the state page
/// each recurrent group reads next.
fn external_blocks(sequence: &Sequence) -> Vec<BlockRef> {
    let blocks = sequence.num_cached_tokens / sequence.block_size;
    let boundary = sequence.block_hashes()[blocks - 1];
    let mut refs: Vec<BlockRef> = (0..blocks)
        .map(|i| BlockRef {
            block_id: sequence.blocks[i],
            hash: sequence.block_hashes()[i],
            kind: BlockKind::KeyValue,
        })
        .collect();
    for (group, state) in sequence.state.iter().enumerate() {
        let read = state.pair(0).expect("the sequence holds state pages").0;
        refs.extend(read.iter().map(|&block_id| BlockRef {
            block_id,
            hash: boundary,
            kind: BlockKind::State { group },
        }));
    }
    refs
}
