use crate::config::SchedulerConfig;
use crate::engine::KVCacheManager;
use crate::engine::StatePage;
use crate::engine::kv_connector::BlockKind;
use crate::engine::kv_connector::BlockRef;
use crate::engine::kv_connector::Matched;
use crate::engine::kv_connector::SchedulerConnector;
use crate::engine::sequence::Sequence;
use crate::engine::sequence::SequenceStatus;
use crate::error::Error;
use crate::error::Result;
use std::collections::VecDeque;

/// Steps of one sequence that may be prepared at once: one running and one waiting for it.
const MAX_STEPS_IN_FLIGHT: usize = 2;

/// What one step reads: each scheduled sequence's index and how many tokens it reads.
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

    pub fn remove(&mut self, index: usize) {
        self.waiting.retain(|&i| i != index);
        self.running.retain(|&i| i != index);
    }

    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    /// Running sequences come first in arrival order, then waiting ones are admitted, all within
    /// the token budget. A sequence with every token already in a step reads the token the step
    /// before it samples, as vLLM v1 schedules a decoding request ahead with a placeholder token.
    /// With `may_preempt` clear, a sequence that cannot get a block waits instead of taking blocks
    /// from another, since the blocks a step in flight reads cannot be freed.
    pub fn schedule(
        &mut self,
        sequences: &mut [Sequence],
        cache: &mut KVCacheManager,
        may_preempt: bool,
        connector: &mut dyn SchedulerConnector,
    ) -> Result<SchedulerOutput> {
        let mut output = SchedulerOutput::default();
        let mut budget = self.config.max_num_batched_tokens;
        let max_model_len = self.config.max_model_len as usize;
        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let index = self.running[i];
            let seq = &mut sequences[index];
            let start = seq.num_computed_tokens + seq.tokens_ahead;
            let known = seq.tokens();
            let limit = known + seq.sampling_in_flight;
            if seq.in_flight >= MAX_STEPS_IN_FLIGHT
                || start >= limit
                || seq.output_len() + seq.sampling_in_flight >= seq.params.max_tokens as usize
                || limit >= max_model_len && start >= known
            {
                i += 1;
                continue;
            }
            let count = self.chunk_size(seq, cache, start, limit, budget, self.running.len() > 1);
            if let Some(fresh) = cache.prepare_step(seq, count) {
                output.fresh_pages.extend(fresh);
                output.num_scheduled_tokens.push((index, count));
                budget -= count;
                i += 1;
            } else if may_preempt {
                // Retry just the blocked row if it survived. Earlier rows own their budget.
                let victim = *self.running.last().unwrap();
                self.preempt_request(victim, sequences, cache);
                output.preempted.push(victim);
            } else {
                break;
            }
        }

        while budget > 0 && self.running.len() < self.config.max_num_seqs {
            let Some(&index) = self.waiting.front() else {
                break;
            };
            let seq = &mut sequences[index];
            if seq.block_size == 0 {
                seq.set_block_size(cache.block_size());
            }
            let (hits, local, junction) = cache.get_computed_blocks(seq);
            seq.shared_prefix_boundary = junction;
            let usable = (seq.tokens() - 1) / cache.block_size();
            let hashes = &seq.block_hashes()[..usable];
            let external = match connector.get_num_new_matched_tokens(seq.request_id, hashes, local)
            {
                Matched::Pending => break,
                Matched::None => 0,
                Matched::Tokens(n) => n,
            };
            if !external.is_multiple_of(cache.block_size())
                || external > usable * cache.block_size() - local
            {
                return Err(Error::Cache("invalid connector prefix length".into()));
            }
            let Some(fresh) = cache.admit(seq, hits, external) else {
                break;
            };
            output.fresh_pages.extend(fresh);
            if external > 0 {
                connector.schedule_load(seq.request_id, external_blocks(seq, local));
            }
            let count = self.chunk_size(
                seq,
                cache,
                seq.num_computed_tokens,
                seq.tokens(),
                budget,
                !self.running.is_empty(),
            );
            self.waiting.pop_front();
            self.running.push(index);
            seq.status = SequenceStatus::Running;
            output.num_scheduled_tokens.push((index, count));
            budget -= count;
        }
        debug_assert!(
            output
                .num_scheduled_tokens
                .iter()
                .enumerate()
                .all(|(i, &(id, n))| {
                    n > 0
                        && !output.num_scheduled_tokens[..i]
                            .iter()
                            .any(|&(other, _)| id == other)
                })
        );
        Ok(output)
    }

    fn chunk_size(
        &self,
        seq: &Sequence,
        cache: &KVCacheManager,
        start: usize,
        limit: usize,
        budget: usize,
        shared: bool,
    ) -> usize {
        let mut count = (limit - start).min(budget);
        let threshold = self.config.long_prefill_token_threshold;
        let prefill_end = seq.num_prompt_tokens().max(seq.tokens() - 1);
        if start < prefill_end {
            if shared && threshold > 0 {
                count = count.min(threshold);
            }
            // A prompt chunk that would cross its sequence's junction ends there, so the
            // state that step writes is kept under the boundary's hash.
            if cache.shared_prefix_checkpoint() && seq.shared_prefix_boundary > start {
                count = count.min(seq.shared_prefix_boundary - start);
            }
            // Materialize the last reachable checkpoint, allowing multiple blocks per forward.
            if cache.keeps_boundary_state() {
                let end = (start + count).min(prefill_end);
                let boundary = end - end % cache.block_size();
                if boundary > start {
                    count = boundary - start;
                }
            }
        }
        count
    }

    fn preempt_request(
        &mut self,
        index: usize,
        sequences: &mut [Sequence],
        cache: &mut KVCacheManager,
    ) {
        sequences[index].status = SequenceStatus::Preempted;
        cache.free_sequence(&mut sequences[index]);
        self.running.retain(|&i| i != index);
        self.waiting.push_front(index);
    }
}

/// The blocks the executor fills from the store for a sequence admitted from it: the
/// key/value blocks of the tokens the store holds and, at their last boundary, the state page
/// each recurrent group reads next.
fn external_blocks(sequence: &Sequence, local: usize) -> Vec<BlockRef> {
    let blocks = sequence.num_cached_tokens / sequence.block_size;
    let boundary = sequence.block_hashes()[blocks - 1];
    let mut refs: Vec<BlockRef> = (local / sequence.block_size..blocks)
        .map(|i| BlockRef {
            block_id: sequence.blocks[i],
            hash: sequence.block_hashes()[i],
            kind: BlockKind::KeyValue,
        })
        .collect();
    for (group, state) in sequence.state.iter().enumerate() {
        let read = state.pair(0).expect("the sequence holds state pages").0;
        refs.extend(
            read.iter()
                .enumerate()
                .map(|(fragment, &block_id)| BlockRef {
                    block_id,
                    hash: boundary,
                    kind: BlockKind::State { group, fragment },
                }),
        );
    }
    refs
}
