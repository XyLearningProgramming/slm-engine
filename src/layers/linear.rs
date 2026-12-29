use crate::kernels;
use crate::weights::Tensor;

pub struct Linear<'a> {
    weight: Tensor<'a>,
}

impl<'a> Linear<'a> {
    pub fn new(weight: Tensor<'a>) -> Self {
        Self { weight }
    }

    pub fn forward(&self, out: &mut [f32], x: &[f32], tokens: usize) {
        kernels::matmul(out, x, tokens, self.weight);
    }
}
