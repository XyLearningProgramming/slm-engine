pub struct RotaryEmbedding {
    theta_scale: f32,
    n_rot: usize,
}

impl RotaryEmbedding {
    pub fn new(n_rot: usize, base: f32) -> Self {
        assert!(n_rot.is_multiple_of(2));
        Self {
            theta_scale: base.powf(-2.0 / n_rot as f32),
            n_rot,
        }
    }

    pub(crate) fn apply_heads(&self, q: &mut [f32], k: &mut [f32], hd: usize, pos: u32) {
        let half = self.n_rot / 2;
        let mut theta = pos as f32;
        for i in 0..half {
            let cos = theta.cos();
            let sin = theta.sin();
            for x in q.chunks_exact_mut(2 * hd).chain(k.chunks_exact_mut(hd)) {
                let (a, b) = (x[i], x[i + half]);
                x[i] = a * cos - b * sin;
                x[i + half] = a * sin + b * cos;
            }
            theta *= self.theta_scale;
        }
    }

    pub fn apply(&self, x: &mut [f32], pos: u32) {
        assert!(x.len() >= self.n_rot);
        self.apply_heads(&mut [], x, x.len(), pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates_neox_pairs_and_leaves_the_rest() {
        let rope = RotaryEmbedding::new(4, 100.0);
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rope.apply(&mut x, 7);
        let expected = [
            -1.2170575, -1.0471863, 2.9186935, 4.347804, 5.0, 6.0, 7.0, 8.0,
        ];
        for (got, &want) in x.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }
}
