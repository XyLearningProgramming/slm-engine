mod scalar;

use crate::kernels::timing::timed;
use crate::weights::Tensor;

/// vLLM's `VocabParallelEmbedding.forward` for one CPU shard. Only the rows selected by this
/// step's token IDs are dequantized.
pub fn embedding(out: &mut [f32], tokens: &[u32], weight: &Tensor) {
    timed(
        |times, spent| times.embedding += spent,
        || scalar::embedding(out, tokens, weight),
    )
}
