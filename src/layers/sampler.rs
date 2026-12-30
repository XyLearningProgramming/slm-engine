use crate::error::Error;
use crate::error::Result;
use crate::sampling::Rng;
use crate::sampling::SamplingParams;

/// Picks the next token from one sequence's logits: the most likely at temperature 0, else a random one
/// by the softmax at that temperature.
pub fn sample(logits: &[f32], params: &SamplingParams, rng: &mut Rng) -> Result<u32> {
    sample_with_temperature(logits, params.temperature, rng)
}

pub(crate) fn sample_with_temperature(
    logits: &[f32],
    temperature: f32,
    rng: &mut Rng,
) -> Result<u32> {
    assert!(!logits.is_empty());
    if temperature < 0.0 {
        return Err(Error::Sampling(
            "temperature is below 0; use 0 for the most likely token".into(),
        ));
    }
    if temperature == 0.0 {
        let mut best = 0;
        let mut best_logit = f32::NEG_INFINITY;
        for (i, &logit) in logits.iter().enumerate() {
            if logit > best_logit {
                best = i;
                best_logit = logit;
            }
        }
        return Ok(best as u32);
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&logit| ((logit as f64 - max as f64) / temperature as f64).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let mut pick = rng.next_f64() * total;
    for (i, &weight) in weights.iter().enumerate() {
        pick -= weight;
        if pick < 0.0 {
            return Ok(i as u32);
        }
    }
    Ok((logits.len() - 1) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temperature: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            ..SamplingParams::default()
        }
    }

    #[test]
    fn picks_the_most_likely_token_at_temperature_zero() {
        let logits = [1.0, 3.0, 2.0, 3.0];
        assert_eq!(sample(&logits, &params(0.0), &mut Rng::new(1)).unwrap(), 1);
    }

    #[test]
    fn follows_the_probabilities_above_temperature_zero() {
        let logits = [0.0, 0.0, 10.0, 0.0];
        let mut rng = Rng::new(7);
        let mut again = Rng::new(7);
        let mut hits = 0;
        for _ in 0..200 {
            let token = sample(&logits, &params(1.0), &mut rng).unwrap();
            assert_eq!(token, sample(&logits, &params(1.0), &mut again).unwrap());
            hits += usize::from(token == 2);
        }
        assert!(hits >= 190, "{hits} of 200 picked the likely token");
        assert_eq!(
            sample(&logits, &params(-1.0), &mut Rng::new(0))
                .err()
                .unwrap()
                .to_string(),
            "sampling: temperature is below 0; use 0 for the most likely token"
        );
    }
}
