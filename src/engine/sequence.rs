use crate::engine::block_manager::{BlockTable, StateBlocks};
use crate::sampling::SamplingParams;

/// Why a sequence stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model produced its end-of-text token.
    Stop,
    /// The sequence reached `max_tokens` or the model's context length.
    Length,
    Aborted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceStatus {
    Waiting,
    Running,
    /// Put back to waiting because the cache was short of blocks; it is recomputed.
    Preempted,
    Finished(FinishReason),
}

/// One request's tokens, its place in the caches, and how far the model has read.
pub struct Sequence {
    pub request_id: u64,
    pub params: SamplingParams,
    pub num_computed_tokens: usize,
    pub status: SequenceStatus,
    prompt: Vec<u32>,
    output: Vec<u32>,
    pub(super) blocks: BlockTable,
    pub(super) state: StateBlocks,
}

impl Sequence {
    pub fn new(request_id: u64, prompt: Vec<u32>, params: SamplingParams) -> Self {
        Self {
            request_id,
            params,
            num_computed_tokens: 0,
            status: SequenceStatus::Waiting,
            prompt,
            output: Vec::new(),
            blocks: BlockTable::new(),
            state: StateBlocks::default(),
        }
    }

    pub fn prompt_token_ids(&self) -> &[u32] {
        &self.prompt
    }

    pub fn output_token_ids(&self) -> &[u32] {
        &self.output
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_prompt_and_output_tokens_in_order() {
        let mut sequence = Sequence::new(7, vec![10, 11], SamplingParams::default());
        sequence.push(12);
        assert_eq!(sequence.tokens(), 3);
        assert_eq!((sequence.token(0), sequence.token(2)), (10, 12));
        assert_eq!(sequence.output_token_ids(), [12]);
    }
}
