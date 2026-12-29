mod activation;
mod attention;
mod dequantize;
mod formats;
mod gdn_attention;
mod matmul;
mod norm;

#[cfg(test)]
mod fixtures;

pub use activation::{sigmoid, silu, softplus};
pub use attention::{attention, cpu_attention_with_kv_cache, do_kv_cache_update, kv_store};
pub use dequantize::dequantize;
pub use gdn_attention::DeltaNetState;
pub(crate) use gdn_attention::{GdnAttention, cpu_gdn_attention_core};
pub use matmul::{dot_f32, matmul};
pub use norm::{l2_norm, rms_norm};
