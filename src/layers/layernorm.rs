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

    /// vLLM's `ops.rms_norm(x, weight, eps)` over every row of the step: the weight's length
    /// of values per row, one row every `stride` values, so a stride above the row length
    /// leaves the rest of each longer row alone.
    pub fn forward(&self, x: &mut [f32], stride: usize) {
        kernels::rms_norm(x, &self.weight, self.weight.len(), stride, self.eps);
    }

    /// vLLM's `ops.fused_add_rms_norm(x, residual, weight, eps)` over every token of the step:
    /// the residual receives the sum with `x`, and the sum is placed in `x` and normalized
    /// there.
    pub fn forward_fused(&self, x: &mut [f32], residual: &mut [f32]) {
        kernels::fused_add_rms_norm(x, residual, &self.weight, self.weight.len(), self.eps);
    }
}
