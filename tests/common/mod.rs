use slm_engine::engine::{ModelRunner, Sequence};

/// Reads a sequence's whole prompt in steps no larger than the runner's step size and returns
/// the logits row of the last prompt token.
pub fn prefill(runner: &mut ModelRunner<'_>, sequence: &mut Sequence) -> usize {
    let mut remaining = sequence.tokens();
    let mut row = None;
    while remaining > 0 {
        let count = remaining.min(runner.config().max_num_batched_tokens);
        let done = runner
            .forward(std::slice::from_mut(sequence), &[count])
            .unwrap();
        if let Some(&(_, logits_row)) = done.first() {
            row = Some(logits_row);
        }
        remaining -= count;
    }
    row.expect("the last prompt token gets logits")
}
