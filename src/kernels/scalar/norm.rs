pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    assert_eq!(x.len(), weight.len());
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
    fn rms_norms_a_fixed_input() {
        let mut x = [1.0, 2.0, 3.0, 4.0];
        let weight = [0.5, 1.0, 1.5, 2.0];
        rms_norm(&mut x, &weight, 1e-6);
        let expected = [0.18257418, 0.73029673, 1.6431677, 2.921187];
        for (got, &want) in x.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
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
