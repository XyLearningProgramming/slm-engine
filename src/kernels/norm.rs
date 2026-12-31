mod scalar;

use crate::kernels::timing::timed;

/// vLLM's `ops.rms_norm(x, weight, eps)`: every row of the step, `hidden` values per row, one
/// row every `stride` values, normalized in place. `stride` is `hidden` over a contiguous
/// `[num_tokens, hidden]` and wider when each row is one part of a longer one.
pub fn rms_norm(x: &mut [f32], weight: &[f32], hidden: usize, stride: usize, eps: f32) {
    timed(
        |times, spent| times.norm += spent,
        || scalar::rms_norm(x, weight, hidden, stride, eps),
    )
}

/// vLLM's `ops.fused_add_rms_norm(x, residual, weight, eps)`: the residual receives the sum
/// with `x`, and the sum is placed in `x` and normalized there, one row of `hidden` values per
/// token over every token of the step.
pub fn fused_add_rms_norm(
    x: &mut [f32],
    residual: &mut [f32],
    weight: &[f32],
    hidden: usize,
    eps: f32,
) {
    timed(
        |times, spent| times.norm += spent,
        || scalar::fused_add_rms_norm(x, residual, weight, hidden, eps),
    )
}

pub fn l2_norm(x: &mut [f32], eps: f32) {
    timed(
        |times, spent| times.norm += spent,
        || scalar::l2_norm(x, eps),
    )
}
