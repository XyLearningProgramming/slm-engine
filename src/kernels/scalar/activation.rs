pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_the_activation_functions() {
        assert!((silu(1.0) - 0.7310586).abs() < 1e-6);
        assert_eq!(silu(0.0), 0.0);
        assert_eq!(sigmoid(0.0), 0.5);
        assert!((sigmoid(2.0) - 0.880797).abs() < 1e-6);
        assert_eq!(softplus(21.0), 21.0);
        assert!((softplus(0.5) - 0.974077).abs() < 1e-6);
        assert!((softplus(-1.0) - 0.31326166).abs() < 1e-6);
    }
}
