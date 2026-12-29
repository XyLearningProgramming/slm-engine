use crate::engine::block_manager::BlockTable;

/// One request's tokens and its place in the caches.
pub struct Sequence {
    prompt: Vec<u32>,
    generated: Vec<u32>,
    pub(super) num_cached: usize,
    pub(super) blocks: BlockTable,
    pub(super) state_block: u32,
}

impl Sequence {
    pub(super) fn new(prompt: Vec<u32>, state_block: u32) -> Self {
        Self {
            prompt,
            generated: Vec::new(),
            num_cached: 0,
            blocks: BlockTable::new(),
            state_block,
        }
    }

    pub fn tokens(&self) -> usize {
        self.prompt.len() + self.generated.len()
    }

    pub fn token(&self, index: usize) -> u32 {
        match self.prompt.get(index) {
            Some(&token) => token,
            None => self.generated[index - self.prompt.len()],
        }
    }

    pub fn push(&mut self, token: u32) {
        self.generated.push(token);
    }

    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    pub(super) fn into_cache(self) -> (BlockTable, u32) {
        (self.blocks, self.state_block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_prompt_and_generated_tokens_in_order() {
        let mut sequence = Sequence::new(vec![10, 11], 0);
        sequence.push(12);
        assert_eq!(sequence.tokens(), 3);
        assert_eq!((sequence.token(0), sequence.token(2)), (10, 12));
        assert_eq!(sequence.generated(), [12]);
    }
}
