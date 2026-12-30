mod cache;
mod scalar;
mod threads;

pub use cache::{CacheFormat, KvLayout, KvView, as_f32};
pub(crate) use scalar::{DeltaNetLayer, delta_net};
pub use scalar::{
    DeltaNetState, StepPages, attention, dequantize, dot_f32, embedding, fused_add_rms_norm,
    kv_store, l2_norm, matmul, rms_norm, rotary_embedding, sigmoid, silu, softplus,
};
pub use threads::{
    ThreadPool, count, default_count, for_chunks, for_chunks_by, for_pieces, for_range, set_count,
};
