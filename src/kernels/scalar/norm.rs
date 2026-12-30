fn norm_row(x: &mut [f32], weight: &[f32], eps: f32) {
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += f64::from(v) * f64::from(v);
    }
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    for (v, w) in x.iter_mut().zip(weight) {
        *v = *v * scale * w;
    }
}

/// vLLM's `ops.rms_norm(x, weight, eps)`: every row of the step, `hidden` values per row, one
/// row every `stride` values, normalized in place. `stride` is `hidden` over a contiguous
/// `[num_tokens, hidden]` and wider when each row is one part of a longer one.
pub fn rms_norm(x: &mut [f32], weight: &[f32], hidden: usize, stride: usize, eps: f32) {
    assert_eq!(weight.len(), hidden);
    assert!(hidden <= stride && x.len().is_multiple_of(stride));
    for row in x.chunks_exact_mut(stride) {
        norm_row(&mut row[..hidden], weight, eps);
    }
}

/// vLLM's `ops.fused_add_rms_norm(x, residual, weight, eps)`: the residual receives the sum
/// with `x`, and the sum is placed in `x` and normalized there, one row of `hidden` values per
/// token over every token of the step.
pub fn fused_add_rms_norm(
    x: &mut [f32],
    residual: &mut [f32],
    weight: &[f32],
    hidden: usize,
    eps: f32,
) {
    assert_eq!(weight.len(), hidden);
    assert_eq!(x.len(), residual.len());
    assert!(x.len().is_multiple_of(hidden));
    for (x, residual) in x
        .chunks_exact_mut(hidden)
        .zip(residual.chunks_exact_mut(hidden))
    {
        for (r, &v) in residual.iter_mut().zip(x.iter()) {
            *r += v;
        }
        x.copy_from_slice(residual);
        norm_row(x, weight, eps);
    }
}

pub fn l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x.iter() {
        sum += f64::from(v) * f64::from(v);
    }
    let mean = (sum / n as f64) as f32;
    let scale = 1.0f32 / (mean + eps / n as f32).sqrt();
    let inv = 1.0f32 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v = *v * scale * inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norms_every_row_of_the_step() {
        // Two tokens of four values, the first row the same fixed input as before.
        let mut x = [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0];
        let weight = [0.5, 1.0, 1.5, 2.0];
        rms_norm(&mut x, &weight, 4, 4, 1e-6);
        let expected = [
            0.18257418, 0.73029673, 1.6431677, 2.921187, 0.7302967, 1.0954451, 1.0954451, 0.7302967,
        ];
        for (got, &want) in x.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn rms_norms_rows_at_a_wider_stride() {
        // One query row of two heads, each a query of four values followed by a gate of four.
        let mut x = [
            1.0, 2.0, 3.0, 4.0, 9.0, 9.0, 9.0, 9.0, 2.0, 4.0, 6.0, 8.0, 7.0, 7.0, 7.0, 7.0,
        ];
        let weight = [1.0, 1.0, 1.0, 1.0];
        rms_norm(&mut x, &weight, 4, 8, 1e-6);
        let mean = |row: [f32; 4]| (row.iter().map(|v| v * v).sum::<f32>()) / 4.0;
        let gates = [[9.0, 9.0, 9.0, 9.0], [7.0, 7.0, 7.0, 7.0]];
        for ((got, gate), row) in x
            .as_chunks::<8>()
            .0
            .iter()
            .zip(gates)
            .zip([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]])
        {
            let scale = 1.0 / (mean(row) + 1e-6).sqrt();
            for (g, &v) in got[..4].iter().zip(&row) {
                assert!((g - v * scale).abs() < 1e-6, "{g} vs {}", v * scale);
            }
            assert_eq!(&got[4..], &gate[..]);
        }
    }

    #[test]
    fn fused_add_norms_the_sum_into_x_and_leaves_it_in_the_residual() {
        let mut x = [1.0, 2.0, 3.0, 4.0];
        let mut residual = [0.1, 0.2, 0.3, 0.4];
        let weight = [0.5, 1.0, 1.5, 2.0];
        fused_add_rms_norm(&mut x, &mut residual, &weight, 4, 1e-6);
        assert_eq!(residual, [1.1, 2.2, 3.3, 4.4]);
        let sum = [1.1f32, 2.2, 3.3, 4.4];
        let mean = (sum.iter().map(|v| v * v).sum::<f32>()) / 4.0;
        let scale = 1.0 / (mean + 1e-6).sqrt();
        for (got, (&v, &w)) in x.iter().zip(sum.iter().zip(&weight)) {
            assert!(
                (got - v * scale * w).abs() < 1e-6,
                "{got} vs {}",
                v * scale * w
            );
        }
    }

    #[test]
    fn l2_norms_a_fixed_input() {
        let mut x = [3.0, 4.0];
        l2_norm(&mut x, 1e-6);
        let expected = [0.59999996, 0.79999995];
        for (got, &want) in x.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }
}
