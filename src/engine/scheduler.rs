use crate::config::SchedulerConfig;
use crate::engine::block_manager::KVCacheManager;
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

    pub fn schedule(
        &mut self,
        sequences: &mut [Sequence],
        cache: &mut KVCacheManager,
    ) -> Result<SchedulerOutput> {
        let mut output = SchedulerOutput::default();
        let mut budget = self.config.max_num_batched_tokens;
        let threshold = self.config.long_prefill_token_threshold;

        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let index = self.running[i];
            let sequence = &sequences[index];
            let remaining = sequence.tokens() - sequence.num_computed_tokens;
            let mut count = remaining.min(budget);
            let prefilling = sequence.num_computed_tokens < sequence.num_prompt_tokens();
            if prefilling && self.running.len() > 1 {
                count = count.min(threshold);
            }
            let sequence = &mut sequences[index];
            if cache
                .allocate_slots(&mut sequence.blocks, sequence.num_computed_tokens, count)
                .is_err()
            {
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
            // A waiting sequence is admitted only if the pool can hold its whole prompt, which
            // it then reserves, so it is not stopped halfway for lack of blocks.
            let sequence = &mut sequences[index];
            let blocks = &mut sequence.blocks;
            let computed = sequence.num_computed_tokens;
            let fits = cache.has_slots_for(blocks.len(), computed, remaining)
                && cache.allocate_state(&mut sequence.state).is_ok();
            let admitted = fits && cache.allocate_slots(blocks, computed, remaining).is_ok();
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
