mod scalar;

use crate::kernels::timing::timed;

/// vLLM's `ops.rotary_embedding(position_ids, query, key, ...)`: every token of the step
/// rotated in place at its own position, over the token's whole query and key rows. A query
/// row holds each head's query followed by that head's gate, so the rotation moves only the
/// query; a key row holds the key heads one after another. The cosine and sine of each pair
/// of rotary dimensions are computed once per position for every head.
pub fn rotary_embedding(
    q: &mut [f32],
    k: &mut [f32],
    positions: &[u32],
    head_dim: usize,
    rotary_dim: usize,
    theta_scale: f32,
) {
    timed(
        |times, spent| times.rotary_embedding += spent,
        || scalar::rotary_embedding(q, k, positions, head_dim, rotary_dim, theta_scale),
    )
}
