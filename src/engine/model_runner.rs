use crate::config::EngineConfig;
use crate::engine::block_manager::KVCacheManager;
use crate::engine::context::ForwardContext;
use crate::engine::sequence::Sequence;
use crate::error::Result;
use crate::models::{Model, ModelInfo};

/// One copy of the model and the caches it runs on; each `forward` is one step.
pub struct ModelRunner<'a> {
    model: Box<dyn Model + 'a>,
    info: ModelInfo,
    config: EngineConfig,
    cache: KVCacheManager,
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
    pub fn new(model: Box<dyn Model + 'a>, config: EngineConfig) -> Result<Self> {
        let info = model.info();
        let cache = KVCacheManager::new(&model.cache_specs(), &config.cache)?;
        Ok(Self {
            model,
            info,
            config,
            cache,
            logits: Vec::new(),
            step: Step::default(),
        })
    }

    pub fn info(&self) -> ModelInfo {
        self.info
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn cache(&mut self) -> &mut KVCacheManager {
        &mut self.cache
    }

    /// Releases everything a sequence holds in the caches, so it starts over when scheduled
    /// again.
    pub fn free(&mut self, sequence: &mut Sequence) {
        self.cache.free_sequence(sequence);
    }

    /// Runs one step over `scheduled`: for each sequence, its index and how many tokens it
    /// reads. A sequence whose tokens are then all read gets a row of logits; the result lists
    /// each such sequence with its row.
    pub fn forward(
        &mut self,
        sequences: &mut [Sequence],
        scheduled: &[(usize, usize)],
    ) -> Result<Vec<(usize, usize)>> {
        let total: usize = scheduled.iter().map(|&(_, count)| count).sum();
        assert!(
            total <= self.config.scheduler.max_num_batched_tokens,
            "a step reads {total} tokens, more than the {} allowed",
            self.config.scheduler.max_num_batched_tokens
        );
        let max_model_len = self.config.scheduler.max_model_len as usize;
        for &(index, count) in scheduled {
            let sequence = &mut sequences[index];
            assert!(
                sequence.num_computed_tokens + count <= sequence.tokens(),
                "a step reads past the end of a sequence"
            );
            assert!(
                sequence.num_computed_tokens + count <= max_model_len,
                "a step reads past max_model_len"
            );
            if sequence.state.current().is_none() {
                self.cache.allocate_state(&mut sequence.state)?;
            }
            self.cache
                .allocate_slots(&mut sequence.blocks, sequence.num_computed_tokens, count)?;
        }

        let step = &mut self.step;
        step.clear();
        let mut table_len = 1;
        for &(index, count) in scheduled {
            let sequence = &sequences[index];
            step.queries.push(step.tokens.len() as u32);
            for position in sequence.num_computed_tokens..sequence.num_computed_tokens + count {
                step.tokens.push(sequence.token(position));
                step.positions.push(position as u32);
            }
            table_len = table_len.max(sequence.blocks.len());
            step.seq_lens
                .push((sequence.num_computed_tokens + count) as u32);
            let (read, write) = sequence.state.current().expect("two state blocks");
            step.state_blocks.extend_from_slice(&[read, write]);
        }
        step.queries.push(step.tokens.len() as u32);
        step.block_tables.resize(scheduled.len() * table_len, 0);
        let mut rows = Vec::new();
        for (b, &(index, count)) in scheduled.iter().enumerate() {
            let sequence = &sequences[index];
            let row = &mut step.block_tables[b * table_len..][..table_len];
            row[..sequence.blocks.len()].copy_from_slice(&sequence.blocks);
            if sequence.num_computed_tokens + count == sequence.tokens() {
                step.logits_indices.push(step.queries[b + 1] - 1);
                rows.push((index, rows.len()));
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
            .forward(&ctx, &mut self.cache.store(), &mut self.logits);
        for &(index, count) in scheduled {
            let sequence = &mut sequences[index];
            sequence.state.flip();
            sequence.num_computed_tokens += count;
        }
        Ok(rows)
    }

    /// One sequence's logits from the last step, as `forward` reported its row.
    pub fn logits(&self, row: usize) -> &[f32] {
        let vocab = self.info.vocab_size as usize;
        &self.logits[row * vocab..][..vocab]
    }
}
