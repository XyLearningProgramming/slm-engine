use crate::kernels;
use crate::weights::Tensor;

pub struct RmsNorm {
    weight: Vec<f32>,
    eps: f32,
}

impl RmsNorm {
    pub fn new(weight: Tensor, eps: f32) -> Self {
        let mut values = vec![0.0; weight.in_dim() * weight.out_dim()];
        kernels::dequantize(weight.bytes(), weight.format(), &mut values);
        Self {
            weight: values,
            eps,
        }
    }

    pub fn forward(&self, x: &mut [f32]) {
        kernels::rms_norm(x, &self.weight, self.eps);
    }
}
