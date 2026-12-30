use super::dequantize;
use crate::weights::Tensor;

/// vLLM's `VocabParallelEmbedding.forward` for one CPU shard. Only the rows
/// selected by this step's token IDs are dequantized.
pub fn embedding(out: &mut [f32], tokens: &[u32], weight: &Tensor) {
    let width = weight.in_dim();
    assert_eq!(out.len(), tokens.len() * width);
    for (row, &token) in out.chunks_exact_mut(width).zip(tokens) {
        dequantize(weight.row(token as usize), weight.format(), row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::scalar::fixtures::f16_bytes;
    use crate::weights::Quant;

    #[test]
    fn embedding_matches_individual_rows_for_repeated_and_reordered_tokens() {
        let mut data = Vec::new();
        for id in 1..=3 {
            data.extend_from_slice(&f16_bytes(id as f32));
            data.extend(0..32);
        }
        let weight = Tensor::from_parts(Quant::Q8_0, 32, 3, data);
        for tokens in [&[][..], &[1], &[2, 0, 1, 2, 0]] {
            let mut out = vec![0.0; tokens.len() * 32];
            embedding(&mut out, tokens, &weight);
            for (&id, row) in tokens.iter().zip(out.as_chunks::<32>().0) {
                let mut expected = [0.0; 32];
                dequantize(weight.row(id as usize), weight.format(), &mut expected);
                assert_eq!(row, &expected);
            }
        }
    }
}
