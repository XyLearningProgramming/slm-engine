use crate::engine::BlockHash;
use crate::engine::BlockTable;
use crate::engine::StateBlocks;
use crate::engine::hash_block_tokens;
use crate::sampling::Rng;
use crate::sampling::SamplingMetadata;
use crate::sampling::SamplingParams;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model produced its end-of-text token.
    Stop,
    /// The sequence reached `max_tokens` or the model's context length.
    Length,
    Aborted,
}

/// What ended a request that stopped before its length: a stop string in its text or a sampled token id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    String(String),
    TokenId(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceStatus {
    Waiting,
    Running,
    /// Put back to waiting because the cache was short of blocks; it is recomputed.
    Preempted,
    Finished(FinishReason),
}

impl SequenceStatus {
    pub fn finished(&self) -> bool {
        matches!(self, Self::Finished(_))
    }
}

/// One request's tokens, its place in the caches, and how far the model has read.
pub struct Sequence {
    pub request_id: u64,
    pub params: SamplingMetadata,
    pub num_computed_tokens: usize,
    /// First external KV block awaiting local publication on successful completion.
    pub(super) loading_from: Option<usize>,
    /// After a failed import, replay from the local cache or the prompt.
    pub(super) load_failed: bool,
    /// Steps prepared but not finished, as one scheduled ahead of the other; their blocks stay allocated.
    pub(super) in_flight: usize,
    /// Tokens those steps read beyond the ones computed, which is where the next step starts.
    pub(super) tokens_ahead: usize,
    /// Steps in flight that sample a token, which count toward the request's length.
    pub(super) sampling_in_flight: usize,
    /// How many steps the sequence has run and prepared, which picks its state pages.
    pub(super) steps: usize,
    pub status: SequenceStatus,
    prompt: Vec<u32>,
    output: Vec<u32>,
    pub(super) blocks: BlockTable,
    pub(super) state: Vec<StateBlocks>,
    /// Tokens of a key/value block; the sequence's block hashes are cut at this size.
    pub(super) block_size: usize,
    /// The hash of every full block of tokens so far, each built on the one before it.
    pub(super) block_hashes: Vec<BlockHash>,
    /// The boundary this request may retire on its next publication. Shared junctions
    /// remain in the cache independently.
    pub(super) replaceable_checkpoint: Option<BlockHash>,
    /// Whole tokens of a shared prefix whose blocks this sequence found but cannot resume
    /// from, where an earlier request with the same tokens stopped; as vLLM's
    /// `Request.shared_prefix_boundary`, zero when there is none.
    pub shared_prefix_boundary: usize,
    /// Tokens a prefix cache hit spared this sequence.
    pub num_cached_tokens: usize,
    pub(super) prefill_reported: bool,
    /// When the request reached the engine, stamped on the caller's thread.
    pub(super) arrival: Instant,
    /// When the core enqueued the request.
    pub(super) queued: Instant,
    /// The first time the sequence was scheduled; set once, before preemptions.
    pub(super) first_scheduled: Option<Instant>,
    /// When the sequence's first and last tokens were booked.
    pub(super) first_token: Option<Instant>,
    pub(super) last_token: Option<Instant>,
    /// The request's generator: seeded by the request, or drawn from the engine's.
    pub(super) rng: Rng,
}

impl Sequence {
    pub fn new(request_id: u64, prompt: Vec<u32>, params: SamplingParams, rng: Rng) -> Self {
        Self {
            request_id,
            params: params.into(),
            num_computed_tokens: 0,
            loading_from: None,
            load_failed: false,
            in_flight: 0,
            tokens_ahead: 0,
            sampling_in_flight: 0,
            steps: 0,
            status: SequenceStatus::Waiting,
            prompt,
            output: Vec::new(),
            blocks: BlockTable::new(),
            state: Vec::new(),
            block_size: 0,
            block_hashes: Vec::new(),
            replaceable_checkpoint: None,
            shared_prefix_boundary: 0,
            num_cached_tokens: 0,
            prefill_reported: false,
            arrival: Instant::now(),
            queued: Instant::now(),
            first_scheduled: None,
            first_token: None,
            last_token: None,
            rng,
        }
    }

    /// Keep a finished slot addressable until reuse without retaining request buffers.
    pub(super) fn retire(&mut self) {
        debug_assert!(self.is_finished() && self.in_flight == 0);
        debug_assert!(self.blocks.is_empty());
        *self = Self {
            status: self.status,
            ..Self::new(
                self.request_id,
                Vec::new(),
                SamplingParams::default(),
                self.rng,
            )
        };
    }

    pub fn prompt_token_ids(&self) -> &[u32] {
        &self.prompt
    }

    pub fn output_token_ids(&self) -> &[u32] {
        &self.output
    }

    pub fn is_finished(&self) -> bool {
        matches!(self.status, SequenceStatus::Finished(_))
    }

    pub fn output_len(&self) -> usize {
        self.output.len()
    }

    pub fn num_prompt_tokens(&self) -> usize {
        self.prompt.len()
    }

    pub fn tokens(&self) -> usize {
        self.prompt.len() + self.output.len()
    }

    pub fn token(&self, index: usize) -> u32 {
        match self.prompt.get(index) {
            Some(&token) => token,
            None => self.output[index - self.prompt.len()],
        }
    }

    pub fn push(&mut self, token: u32) {
        self.output.push(token);
        self.hash_blocks();
    }

    /// Cuts the block size the cache uses and hashes every full block of tokens again.
    pub fn set_block_size(&mut self, block_size: usize) {
        self.block_size = block_size;
        self.block_hashes.clear();
        self.hash_blocks();
    }

    fn hash_blocks(&mut self) {
        if self.block_size == 0 {
            return;
        }
        while (self.prompt.len() + self.output.len()) / self.block_size > self.block_hashes.len() {
            let start = self.block_hashes.len() * self.block_size;
            let tokens: Vec<u32> = (start..start + self.block_size)
                .map(|i| self.token(i))
                .collect();
            let parent = self.block_hashes.last().copied().unwrap_or(0);
            let hash = hash_block_tokens(parent, &tokens);
            self.block_hashes.push(hash);
        }
    }

    pub fn block_hashes(&self) -> &[BlockHash] {
        &self.block_hashes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retiring_a_slot_drops_its_request_buffers() {
        for reason in [FinishReason::Aborted, FinishReason::Length] {
            let params = SamplingParams {
                stop_token_ids: vec![9; 1024],
                ..Default::default()
            };
            let mut seq = Sequence::new(7, vec![1; 64], params, Rng::new(0));
            seq.set_block_size(4);
            seq.push(2);
            seq.status = SequenceStatus::Finished(reason);
            seq.retire();
            assert!(seq.is_finished());
            assert_eq!(seq.prompt.capacity(), 0);
            assert_eq!(seq.output.capacity(), 0);
            assert!(seq.params.stop_token_ids.is_empty());
            assert_eq!(seq.block_hashes.capacity(), 0);
        }
    }

    #[test]
    fn reads_prompt_and_output_tokens_in_order() {
        let mut sequence = Sequence::new(7, vec![10, 11], SamplingParams::default(), Rng::new(0));
        sequence.push(12);
        assert_eq!(sequence.tokens(), 3);
        assert_eq!((sequence.token(0), sequence.token(2)), (10, 12));
        assert_eq!(sequence.output_token_ids(), [12]);
    }
}
