mod activation;
mod attention;
mod delta_net;
mod dequantize;
mod embedding;
mod formats;
mod matmul;
mod norm;
mod rotary_embedding;

#[cfg(test)]
mod fixtures;

pub use activation::{sigmoid, silu, softplus};
pub use attention::{attention, kv_store};
pub(crate) use delta_net::{DeltaNetLayer, delta_net};
pub use delta_net::{DeltaNetState, StepPages};
pub use dequantize::dequantize;
pub use embedding::embedding;
pub use matmul::{dot_f32, matmul};
pub use norm::{fused_add_rms_norm, l2_norm, rms_norm};
pub use rotary_embedding::rotary_embedding;
