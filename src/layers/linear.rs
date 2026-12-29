use crate::kernels;
use crate::weights::Tensor;

pub struct Linear {
    weight: Tensor,
}

impl Linear {
    pub fn new(weight: Tensor) -> Self {
        Self { weight }
    }

    pub fn forward(&self, out: &mut [f32], x: &[f32], tokens: usize) {
        kernels::matmul(out, x, tokens, &self.weight);
    }
}
