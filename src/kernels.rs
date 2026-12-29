mod cache;
mod scalar;
mod threads;

pub use cache::{CacheFormat, KvLayout, KvView, as_f32};
pub use scalar::{
    DeltaNetState, attention, cpu_attention_with_kv_cache, dequantize, do_kv_cache_update, dot_f32,
    kv_store, l2_norm, matmul, rms_norm, sigmoid, silu, softplus,
};
pub(crate) use scalar::{GdnAttention, cpu_gdn_attention_core};
pub use threads::{
    ThreadPool, count, default_count, for_chunks, for_chunks_by, for_pieces, for_range, set_count,
};
