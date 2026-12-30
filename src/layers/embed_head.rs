use crate::kernels;
use crate::weights::Tensor;

pub struct EmbedHead {
    weight: Tensor,
}

impl EmbedHead {
    pub fn new(weight: Tensor) -> Self {
        Self { weight }
    }

    pub fn embed(&self, out: &mut [f32], tokens: &[u32]) {
        kernels::embedding(out, tokens, &self.weight);
    }

    pub fn logits(&self, out: &mut [f32], x: &[f32], tokens: usize) {
        kernels::matmul(out, x, tokens, &self.weight);
    }

    pub fn in_dim(&self) -> usize {
        self.weight.in_dim()
    }

    pub fn vocab_size(&self) -> usize {
        self.weight.out_dim()
    }
}
