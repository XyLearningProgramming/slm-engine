use crate::config::SchedulerConfig;
use crate::engine::KVCacheManager;
use crate::engine::kv_connector::Matched;
use crate::engine::kv_connector::SchedulerConnector;
use crate::engine::sequence::Sequence;
use crate::engine::sequence::SequenceStatus;
use crate::error::Error;
use crate::error::Result;
use std::collections::HashMap;
use std::collections::VecDeque;
use std::time::Instant;

/// One scheduled sequence in a batch. A position at or past `known` reads the token the step
/// before samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchEntry {
    pub index: usize,
    /// The runner knows the sequence by this id across batches, since slots are reused.
    pub request_id: u64,
    pub count: usize,
    pub step: usize,
    pub(super) known: usize,
}

impl BatchEntry {
    pub fn new(index: usize, count: usize, sequence: &Sequence) -> Self {
        Self {
            index,
            request_id: sequence.request_id,
            count,
            step: sequence.steps,
            known: sequence.tokens() - sequence.num_computed_tokens - sequence.tokens_ahead,
        }
    }

    /// Whether the step reads through the sequence's last token and so samples one.
    pub fn samples(&self) -> bool {
        self.count >= self.known
    }
}

/// Steps of one sequence that may be prepared at once: one running and one waiting for it.
pub(super) const MAX_CONCURRENT_BATCHES: usize = 2;

/// What one step reads: each scheduled sequence's index and how many tokens it reads.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SchedulerOutput {
    pub num_scheduled_tokens: Vec<(usize, usize)>,
    /// The sequences put back to waiting in this step because blocks ran out.
    pub preempted: Vec<usize>,
    /// A connector lookup needs another poll, even if no batch can run yet.
    pub waiting_for_connector: bool,
    /// Tokens the prefix cache was queried for at admission, and the tokens it was holding, as
    /// vLLM's `PrefixCacheStats` records them.
    pub prefix_cache_queries: usize,
    pub prefix_cache_hits: usize,
}

/// Orders sequences over steps, as the vLLM v1 scheduler does: running sequences come first in
/// arrival order, then waiting ones are admitted, all within a step's token budget.
pub struct Scheduler {
    config: SchedulerConfig,
    waiting: VecDeque<usize>,
    running: Vec<usize>,
    // Like vLLM's WAITING_FOR_REMOTE_KVS, these own blocks but no forward slot.
    loading: HashMap<u64, usize>,
    loaded: VecDeque<usize>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            waiting: VecDeque::new(),
            running: Vec::new(),
            loading: HashMap::new(),
            loaded: VecDeque::new(),
        }
    }

    pub fn add(&mut self, index: usize) {
        self.waiting.push_back(index);
    }

    pub fn remove(&mut self, index: usize) {
        self.loaded.retain(|&i| i != index);
        self.waiting.retain(|&i| i != index);
        self.running.retain(|&i| i != index);
    }

    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty()
            && self.running.is_empty()
            && self.loading.is_empty()
            && self.loaded.is_empty()
    }

    pub(super) fn has_pending_loads(&self) -> bool {
        !self.loading.is_empty()
    }

    pub(super) fn held_for_load(&self, id: u64) -> bool {
        self.loading.contains_key(&id)
    }

    pub(super) fn finish_load(
        &mut self,
        id: u64,
        success: bool,
        sequences: &mut [Sequence],
        cache: &mut KVCacheManager,
    ) -> Result<usize> {
        let index = self
            .loading
            .remove(&id)
            .ok_or_else(|| Error::Cache("unexpected connector load completion".into()))?;
        let seq = &mut sequences[index];
        if !seq.is_finished() {
            if success {
                self.loaded.push_back(index);
            } else {
                cache.free_sequence(seq);
                seq.load_failed = true;
                self.waiting.push_front(index);
            }
        }
        Ok(index)
    }

    // A second request can borrow the imported boundary after the first
    // successful forward. Until then, avoid another read and private copy.
    fn importing(&self, sequences: &[Sequence], hash: crate::engine::BlockHash) -> bool {
        self.loading.values().chain(&self.running).any(|&index| {
            let seq = &sequences[index];
            seq.loading_from.is_some()
                && seq.block_hashes[seq.num_computed_tokens / seq.block_size - 1] == hash
        })
    }

    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    pub fn num_waiting(&self, sequences: &[Sequence]) -> usize {
        self.waiting.len()
            + self.loaded.len()
            + self
                .loading
                .values()
                .filter(|&&i| !sequences[i].is_finished())
                .count()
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
            // The next step could overwrite the imported state before its load is confirmed.
            if seq.loading_from.is_some()
                || seq.in_flight >= MAX_CONCURRENT_BATCHES
                || start >= limit
                || seq.output_len() + seq.sampling_in_flight >= seq.params.max_tokens as usize
                || limit >= max_model_len && start >= known
            {
                i += 1;
                continue;
            }
            let count = self.chunk_size(seq, cache, start, limit, budget, self.running.len() > 1);
            if cache.prepare_step(seq, count) {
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

        // Leave deferred requests in arrival order and probe each at most once per pass.
        let mut deferred = 0;
        while budget > 0 && self.running.len() < self.config.max_num_seqs {
            // Loaded requests already own their reservations. They can run even if
            // the first waiting request cannot acquire any blocks.
            let index = if let Some(index) = self.loaded.pop_front() {
                index
            } else {
                let Some(&index) = self.waiting.get(deferred) else {
                    break;
                };
                let seq = &mut sequences[index];
                if seq.block_size == 0 {
                    seq.set_block_size(cache.block_size());
                }
                let (hits, local, junction) = cache.get_computed_blocks(seq);
                let usable = (seq.tokens() - 1) / cache.block_size();
                let hashes = &seq.block_hashes()[..usable];
                let matched = if seq.load_failed {
                    Matched::None
                } else {
                    connector.get_num_new_matched_tokens(seq.request_id, hashes, local)
                };
                let external = match matched {
                    Matched::Pending => {
                        output.waiting_for_connector = true;
                        deferred += 1;
                        continue;
                    }
                    Matched::None => 0,
                    Matched::Tokens(n) => n,
                };
                if !external.is_multiple_of(cache.block_size())
                    || external > usable * cache.block_size() - local
                {
                    return Err(Error::Cache("invalid connector prefix length".into()));
                }
                if external > 0 && connector.load_async() {
                    let boundary = hashes[(local + external) / cache.block_size() - 1];
                    if self.loading.len() >= self.config.max_num_seqs
                        || self.importing(sequences, boundary)
                    {
                        deferred += 1;
                        continue;
                    }
                }
                if external == 0
                    && cache.shared_prefix_checkpoint()
                    && cache.num_state_groups() > 0
                    && sequences[index].status == SequenceStatus::Waiting
                    && !sequences[index].load_failed
                    && let Some(returned) = self.wait_for_shared_prefill(
                        sequences,
                        index,
                        local,
                        &mut output.num_scheduled_tokens,
                    )
                {
                    budget += returned;
                    deferred += 1;
                    continue;
                }
                let seq = &mut sequences[index];
                if !cache.admit(seq, hits, external) {
                    break;
                }
                // Count the first admission, before an async load can yield its slot.
                if seq.status != SequenceStatus::Preempted && !seq.load_failed {
                    output.prefix_cache_queries += seq.tokens();
                    output.prefix_cache_hits += local;
                }
                self.waiting.remove(deferred);
                seq.shared_prefix_boundary = junction;
                if external > 0 {
                    connector.schedule_load(seq.request_id, cache.blocks_for_load(seq, local));
                    if connector.load_async() {
                        self.loading.insert(seq.request_id, index);
                        continue;
                    }
                }
                index
            };
            let seq = &mut sequences[index];
            let mut count = self.chunk_size(
                seq,
                cache,
                seq.num_computed_tokens,
                seq.tokens(),
                budget,
                !self.running.is_empty(),
            );
            // Only a cold request admitted alone may need an earlier stop.
            // Leave overlapping prompts to the exact shared-prefix probe.
            if self.is_idle()
                && seq.status == SequenceStatus::Waiting
                && let Some(boundary) = cache.prefill_checkpoint(seq)
            {
                count = count.min(boundary);
            }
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

    /// Record lookahead only after the batch has been submitted successfully.
    pub fn update_after_schedule(sequences: &mut [Sequence], entries: &[BatchEntry]) {
        for entry in entries {
            let seq = &mut sequences[entry.index];
            debug_assert_eq!(seq.request_id, entry.request_id);
            debug_assert_eq!(seq.steps, entry.step);
            if seq.first_scheduled.is_none() {
                seq.first_scheduled = Some(Instant::now());
            }
            seq.in_flight += 1;
            seq.tokens_ahead += entry.count;
            seq.sampling_in_flight += usize::from(entry.samples());
            seq.steps += 1;
        }
    }

    /// Retire every submitted row, publishing only work that actually ran.
    /// The core can release previously finished requests once their last row drains.
    pub fn update_from_output(
        sequences: &mut [Sequence],
        entries: &[BatchEntry],
        dropped: &[usize],
        cache: &mut KVCacheManager,
    ) -> Vec<usize> {
        let mut drained = Vec::new();
        for entry in entries {
            let seq = &mut sequences[entry.index];
            debug_assert_eq!(seq.request_id, entry.request_id);
            debug_assert_eq!(seq.steps - seq.in_flight, entry.step);
            seq.in_flight -= 1;
            seq.tokens_ahead -= entry.count;
            seq.sampling_in_flight -= usize::from(entry.samples());
            if seq.is_finished() {
                if seq.in_flight == 0 {
                    drained.push(entry.index);
                }
            } else if !dropped.contains(&entry.index) {
                let start = seq.num_computed_tokens;
                seq.num_computed_tokens += entry.count;
                cache.cache_blocks(seq, start..seq.num_computed_tokens, entry.step + 1);
            }
        }
        drained
    }

    /// If a running prompt can supply a shared checkpoint, leave the sibling
    /// unreserved until a normal cache probe finds it. Return any budget saved
    /// by ending this batch at the junction. Submitted batches cannot change.
    fn wait_for_shared_prefill(
        &self,
        sequences: &mut [Sequence],
        index: usize,
        local: usize,
        scheduled: &mut [(usize, usize)],
    ) -> Option<usize> {
        const MIN_SAVING: usize = 128;
        let waiting = &sequences[index];
        let block = waiting.block_size;
        // The last token must still run for its logits.
        let usable = (waiting.num_prompt_tokens() - 1) / block;
        if usable * block < MIN_SAVING || usable * block <= local {
            return None;
        }
        for &leader in &self.running {
            let active = &sequences[leader];
            if active.loading_from.is_some()
                || active.num_computed_tokens >= active.num_prompt_tokens()
            {
                continue;
            }
            let row = scheduled.iter_mut().find(|(i, _)| *i == leader);
            if row.is_none() && active.in_flight == 0 {
                continue;
            }
            let start = active.num_computed_tokens + active.tokens_ahead;
            let known = active.shared_prefix_boundary;
            let shared = active
                .block_hashes()
                .iter()
                .zip(waiting.block_hashes())
                .take(usable.min(active.num_prompt_tokens() / block))
                .take_while(|(a, b)| a == b)
                .count()
                * block;
            let boundary = if known == 0 { shared } else { known };
            if boundary > shared || boundary <= local.max(active.num_computed_tokens) {
                continue;
            }
            // A planned stop can still be in flight after the next step starts.
            if known >= MIN_SAVING && start >= known {
                return Some(0);
            }
            if start > boundary || boundary - local < MIN_SAVING {
                continue;
            }
            let mut returned = 0;
            if start < boundary
                && let Some((_, count)) = row
            {
                returned = (*count).saturating_sub(boundary - start);
                *count -= returned;
            }
            sequences[leader].shared_prefix_boundary = boundary;
            return Some(returned);
        }
        None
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
