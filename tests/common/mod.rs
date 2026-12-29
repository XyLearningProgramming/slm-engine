use slm_engine::engine::Batch;
use slm_engine::engine::KVCacheManager;
use slm_engine::engine::ModelRunner;
use slm_engine::engine::Sequence;
use slm_engine::sampling::Rng;
use slm_engine::sampling::SamplingParams;
use std::ops::Deref;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

/// A greedy sequence for these prompt token ids.
pub fn sequence(prompt: Vec<u32>) -> Sequence {
    static IDS: AtomicU64 = AtomicU64::new(0);
    Sequence::new(
        IDS.fetch_add(1, Ordering::Relaxed),
        prompt,
        SamplingParams {
            temperature: 0.0,
            // The caller feeds the tokens, so the step is never cut short by the length.
            max_tokens: u32::MAX,
            ..SamplingParams::default()
        },
        Rng::new(0),
    )
}

/// The model runner in process with the cache manager beside it, as the engine core has them
/// on one thread: `step` prepares a batch, runs it and books it, without a scheduler.
pub struct Runner {
    pub cache: KVCacheManager,
    runner: ModelRunner,
    /// State pages the scheduler handed out, zeroed by the next step.
    pub fresh: Vec<slm_engine::engine::StatePage>,
}

impl Runner {
    pub fn new(
        model: Box<dyn slm_engine::models::Model>,
        config: slm_engine::config::EngineConfig,
    ) -> slm_engine::error::Result<Self> {
        let (cache, runner) = ModelRunner::new(model, config, None)?;
        Ok(Self {
            cache,
            runner,
            fresh: Vec::new(),
        })
    }

    pub fn free(&mut self, sequence: &mut Sequence) {
        self.cache.free_sequence(sequence);
    }
}

impl Deref for Runner {
    type Target = ModelRunner;

    fn deref(&self) -> &ModelRunner {
        &self.runner
    }
}

static BATCH_IDS: AtomicU64 = AtomicU64::new(0);

/// Runs one step of the runner directly, without the scheduler, and returns each sequence
/// whose tokens the step read to the end with its row of logits.
pub fn step(
    runner: &mut Runner,
    sequences: &mut [Sequence],
    scheduled: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    for &(index, count) in scheduled {
        let sequence = &mut sequences[index];
        runner
            .fresh
            .extend(runner.cache.prepare_step(sequence, count).unwrap());
    }
    execute(runner, sequences, scheduled)
}

pub fn execute(
    runner: &mut Runner,
    sequences: &mut [Sequence],
    scheduled: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let id = BATCH_IDS.fetch_add(1, Ordering::Relaxed);
    let mut batch = Batch::prepare(
        &runner.cache,
        sequences,
        scheduled,
        runner.runner.config(),
        id,
    )
    .unwrap();
    batch.add_zero_pages(std::mem::take(&mut runner.fresh));
    let output = runner.runner.execute(&batch).unwrap();
    runner
        .cache
        .complete(sequences, batch.entries(), &output.dropped);
    output
        .samples
        .iter()
        .enumerate()
        .map(|(row, sample)| (sample.index, row))
        .collect()
}

/// Reads a sequence's whole prompt in steps no larger than the runner's step budget and
/// returns the logits row of the last prompt token.
pub fn prefill(runner: &mut Runner, sequence: &mut Sequence) -> usize {
    let mut remaining = sequence.num_prompt_tokens();
    let mut row = None;
    while remaining > 0 {
        let count = remaining.min(runner.config().scheduler.max_num_batched_tokens);
        let done = step(runner, std::slice::from_mut(sequence), &[(0, count)]);
        if let Some(&(_, logits_row)) = done.first() {
            row = Some(logits_row);
        }
        remaining -= count;
    }
    row.expect("the last prompt token gets logits")
}
