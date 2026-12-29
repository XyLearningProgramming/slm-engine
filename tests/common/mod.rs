use slm_engine::engine::{ModelRunner, Sequence};
use slm_engine::sampling::SamplingParams;

/// A greedy sequence for these prompt token ids.
pub fn sequence(prompt: Vec<u32>) -> Sequence {
    Sequence::new(
        0,
        prompt,
        SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        },
    )
}

/// Runs one step of the runner directly, without the scheduler.
pub fn step(
    runner: &mut ModelRunner<'_>,
    sequences: &mut [Sequence],
    scheduled: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    runner.forward(sequences, scheduled).unwrap()
}

/// Reads a sequence's whole prompt in steps no larger than the runner's step budget and returns
/// the logits row of the last prompt token.
pub fn prefill(runner: &mut ModelRunner<'_>, sequence: &mut Sequence) -> usize {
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
