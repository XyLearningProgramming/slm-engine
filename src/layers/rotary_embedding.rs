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

    pub fn apply(&self, x: &mut [f32], pos: u32) {
        assert!(x.len() >= self.n_rot);
        let half = self.n_rot / 2;
        let mut theta = pos as f32;
        for i in 0..half {
            let cos = theta.cos();
            let sin = theta.sin();
            let x0 = x[i];
            let x1 = x[i + half];
            x[i] = x0 * cos - x1 * sin;
            x[i + half] = x0 * sin + x1 * cos;
            theta *= self.theta_scale;
        }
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
