mod cache;
mod scalar;
mod threads;

pub use cache::{CacheFormat, KvLayout, KvView, as_f32};
pub use scalar::{
    attention, dequantize, dot_f32, kv_store, l2_norm, matmul, rms_norm, sigmoid, silu, softplus,
};
pub use threads::{
    count, default_count, for_chunks, for_chunks_by, for_pieces, for_range, set_count,
};
