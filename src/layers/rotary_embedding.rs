use crate::kernels;

pub struct RotaryEmbedding {
    theta_scale: f32,
    n_rot: usize,
}

impl RotaryEmbedding {
    pub fn new(n_rot: usize, base: f32) -> Self {
        assert!(n_rot.is_multiple_of(2));
        Self {
            theta_scale: base.powf(-2.0 / n_rot as f32),
            n_rot,
        }
    }

    /// vLLM's `ops.rotary_embedding(position_ids, query, key, ...)` over every token of the
    /// step, each at its own position: the query rows hold each head's query followed by that
    /// head's gate, the key rows the key heads.
    pub fn apply(&self, q: &mut [f32], k: &mut [f32], positions: &[u32], head_dim: usize) {
        kernels::rotary_embedding(q, k, positions, head_dim, self.n_rot, self.theta_scale);
    }
}
