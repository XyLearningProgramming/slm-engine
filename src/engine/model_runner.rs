use crate::config::Config;
use crate::engine::block_manager::BlockManager;
use crate::engine::context::ForwardContext;
use crate::engine::sequence::Sequence;
use crate::error::{Error, Result};
use crate::models::{Model, ModelInfo};

/// One copy of the model and the caches it runs on; each `forward` is one step.
pub struct ModelRunner<'a> {
    model: Box<dyn Model + 'a>,
    info: ModelInfo,
    config: Config,
    blocks: BlockManager,
    logits: Vec<f32>,
    step: Step,
}

#[derive(Default)]
struct Step {
    tokens: Vec<u32>,
    positions: Vec<u32>,
    queries: Vec<u32>,
    seq_lens: Vec<u32>,
    block_tables: Vec<u32>,
    state_blocks: Vec<u32>,
    logits_indices: Vec<u32>,
}

impl Step {
    fn clear(&mut self) {
        let Self {
            tokens,
            positions,
            queries,
            seq_lens,
            block_tables,
            state_blocks,
            logits_indices,
        } = self;
        tokens.clear();
        positions.clear();
        queries.clear();
        seq_lens.clear();
        block_tables.clear();
        state_blocks.clear();
        logits_indices.clear();
    }
}

impl<'a> ModelRunner<'a> {
    pub fn new(model: Box<dyn Model + 'a>, config: &Config) -> Result<Self> {
        let info = model.info();
        let blocks = BlockManager::new(&model.cache_specs(), config)?;
        Ok(Self {
            model,
            info,
            config: config.clone(),
            blocks,
            logits: Vec::new(),
            step: Step::default(),
        })
    }

    pub fn info(&self) -> ModelInfo {
        self.info
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// A new sequence for this prompt; it holds a state block but no key/value blocks yet.
    pub fn add(&mut self, prompt: Vec<u32>) -> Result<Sequence> {
        let state_block = self.blocks.allocate_state()?;
        Ok(Sequence::new(prompt, state_block))
    }

    pub fn remove(&mut self, sequence: Sequence) {
        let (blocks, state_block) = sequence.into_cache();
        self.blocks.free(&blocks);
        self.blocks.free_state(state_block);
    }

    /// Reads `counts[b]` further tokens of sequence `b`, all in one step. Afterwards a sequence
    /// whose tokens are all read has a row of logits; the result lists each such sequence with
    /// its row.
    pub fn forward(
        &mut self,
        sequences: &mut [Sequence],
        counts: &[usize],
    ) -> Result<Vec<(usize, usize)>> {
        assert_eq!(
            sequences.len(),
            counts.len(),
            "each sequence needs a token count"
        );
        let total: usize = counts.iter().sum();
        assert!(
            total <= self.config.max_num_batched_tokens,
            "a step reads {total} tokens, more than the {} allowed",
            self.config.max_num_batched_tokens
        );
        for (sequence, &count) in sequences.iter_mut().zip(counts) {
            assert!(
                sequence.num_cached + count <= sequence.tokens(),
                "a step reads past the end of a sequence"
            );
            if sequence.num_cached + count > self.info.context_length as usize {
                return Err(Error::Cache(format!(
                    "a sequence would grow past the model's context of {} tokens",
                    self.info.context_length
                )));
            }
            self.blocks
                .allocate(&mut sequence.blocks, sequence.num_cached, count)?;
        }

        let step = &mut self.step;
        step.clear();
        let mut table_len = 1;
        for (sequence, &count) in sequences.iter().zip(counts) {
            step.queries.push(step.tokens.len() as u32);
            for position in sequence.num_cached..sequence.num_cached + count {
                step.tokens.push(sequence.token(position));
                step.positions.push(position as u32);
            }
            table_len = table_len.max(sequence.blocks.len());
            step.seq_lens.push((sequence.num_cached + count) as u32);
            step.state_blocks.push(sequence.state_block);
        }
        step.queries.push(step.tokens.len() as u32);
        step.block_tables.resize(sequences.len() * table_len, 0);
        let mut rows = Vec::new();
        for (b, (row, sequence)) in step
            .block_tables
            .chunks_exact_mut(table_len)
            .zip(sequences.iter())
            .enumerate()
        {
            row[..sequence.blocks.len()].copy_from_slice(&sequence.blocks);
            if sequence.num_cached + counts[b] == sequence.tokens() {
                step.logits_indices.push(step.queries[b + 1] - 1);
                rows.push((b, rows.len()));
            }
        }
        self.logits.clear();
        self.logits
            .resize(rows.len() * self.info.vocab_size as usize, 0.0);
        let ctx = ForwardContext {
            tokens: &step.tokens,
            positions: &step.positions,
            queries: &step.queries,
            seq_lens: &step.seq_lens,
            block_tables: &step.block_tables,
            state_blocks: &step.state_blocks,
            logits_indices: &step.logits_indices,
        };
        self.model
            .forward(&ctx, &mut self.blocks.store(), &mut self.logits);
        for (sequence, &count) in sequences.iter_mut().zip(counts) {
            sequence.num_cached += count;
        }
        Ok(rows)
    }

    /// One sequence's logits from the last step, as `forward` reported its row.
    pub fn logits(&self, row: usize) -> &[f32] {
        let vocab = self.info.vocab_size as usize;
        &self.logits[row * vocab..][..vocab]
    }
}
