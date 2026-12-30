/// vLLM's `ops.rotary_embedding(position_ids, query, key, ...)`: every token of the step
/// rotated in place at its own position, over the token's whole query and key rows. A query
/// row holds each head's query followed by that head's gate, so the rotation moves only the
/// query; a key row holds the key heads one after another. The cosine and sine of each pair
/// of rotary dimensions are computed once per position for every head.
pub fn rotary_embedding(
    q: &mut [f32],
    k: &mut [f32],
    positions: &[u32],
    head_dim: usize,
    rotary_dim: usize,
    theta_scale: f32,
) {
    let half = rotary_dim / 2;
    let q_row = q.len() / positions.len();
    let kv_row = k.len() / positions.len();
    assert!(
        q_row.is_multiple_of(2 * head_dim) && kv_row.is_multiple_of(head_dim),
        "the query and key rows hold whole heads"
    );
    for (t, &pos) in positions.iter().enumerate() {
        let q = &mut q[t * q_row..][..q_row];
        let k = &mut k[t * kv_row..][..kv_row];
        let mut theta = pos as f32;
        for i in 0..half {
            let cos = theta.cos();
            let sin = theta.sin();
            for x in q
                .chunks_exact_mut(2 * head_dim)
                .chain(k.chunks_exact_mut(head_dim))
            {
                let (a, b) = (x[i], x[i + half]);
                x[i] = a * cos - b * sin;
                x[i + half] = a * sin + b * cos;
            }
            theta *= theta_scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two tokens, the first at position 7 and the second at position 1, each with two query
    /// heads of [query | gate] and one key head; only the first half of each head rotates.
    #[test]
    fn rotates_neox_pairs_and_leaves_the_rest() {
        let head = |query: f32, gate: f32| -> Vec<f32> {
            [
                query,
                2.0 * query,
                3.0 * query,
                4.0 * query,
                5.0 * query,
                6.0 * query,
                7.0 * query,
                8.0 * query,
                gate,
                2.0 * gate,
                3.0 * gate,
                4.0 * gate,
                5.0 * gate,
                6.0 * gate,
                7.0 * gate,
                8.0 * gate,
            ]
            .to_vec()
        };
        let mut q = [
            head(1.0, 0.1),
            head(-1.0, -0.1),
            head(1.0, 0.1),
            head(-1.0, -0.1),
        ]
        .concat();
        let mut k = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
        ];
        rotary_embedding(&mut q, &mut k, &[7, 1], 8, 4, 100.0f32.powf(-2.0 / 4.0));

        // Position 7: the known rotation of the pairs (1, 3) and (2, 4), and position 1.
        // The first token's first head holds the values the old single-row test rotated.
        let want7 = [-1.2170575, -1.0471863, 2.9186935, 4.347804];
        for (got, &want) in q[..4].iter().zip(&want7) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
        // The pair (a, b) rotates at the first theta and (c, d) at the second.
        let want = |(c_hi, s_hi): (f32, f32),
                    (c_lo, s_lo): (f32, f32),
                    (a, b, c, d): (f32, f32, f32, f32)| {
            [
                a * c_hi - b * s_hi,
                c * c_lo - d * s_lo,
                a * s_hi + b * c_hi,
                c * s_lo + d * c_lo,
            ]
        };
        for (t, (hi, lo)) in [
            (
                0usize,
                ((7.0f32.cos(), 7.0f32.sin()), (0.7f32.cos(), 0.7f32.sin())),
            ),
            (
                1,
                ((1.0f32.cos(), 1.0f32.sin()), (0.1f32.cos(), 0.1f32.sin())),
            ),
        ] {
            let heads = &mut q[t * 32..][..32];
            let (head0, head1) = heads.split_at_mut(16);
            let key = &k[t * 8..][..8];
            let positive = want(hi, lo, (1.0, 3.0, 2.0, 4.0));
            let negative = want(hi, lo, (-1.0, -3.0, -2.0, -4.0));
            for (got, &want) in head0[..4].iter().zip(&positive) {
                assert!((got - want).abs() < 1e-5, "{got} vs {want}");
            }
            for (got, &want) in head1[..4].iter().zip(&negative) {
                assert!((got - want).abs() < 1e-5, "{got} vs {want}");
            }
            for (got, &want) in key[..4].iter().zip(&positive) {
                assert!((got - want).abs() < 1e-5, "{got} vs {want}");
            }
            // The values past the rotary dimensions and every gate stay as they were.
            assert_eq!(&head0[4..12], &[5.0, 6.0, 7.0, 8.0, 0.1, 0.2, 0.3, 0.4][..]);
            assert_eq!(&head0[12..], &[0.5, 0.6, 0.7, 0.8][..]);
            assert_eq!(&key[4..], &[5.0, 6.0, 7.0, 8.0][..]);
        }
    }
}
