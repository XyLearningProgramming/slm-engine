#[cfg(target_arch = "x86_64")]
mod avx2;
mod rows;
mod scalar;

use crate::kernels::timing::timed;
use crate::weights::Tensor;

pub use scalar::dot_f32;

/// `out[tokens][out_dim]` is `x[tokens][in_dim]` times the weight rows: each token's activations are
/// rounded once, and every weight row is read once for all the tokens.
pub fn matmul(out: &mut [f32], x: &[f32], tokens: usize, weight: &Tensor) {
    timed(
        |times, spent| times.matmul += spent,
        || rows::matmul(out, x, tokens, weight),
    )
}
