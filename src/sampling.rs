use std::sync::Arc;

/// What a request's outputs hold, as vLLM's `RequestOutputKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestOutputKind {
    /// Every output holds every token generated so far and their text.
    Cumulative,
    /// Every output holds the tokens generated since the output before and their text.
    Delta,
    /// Only the output in which the request stops is produced, holding every token.
    FinalOnly,
}

/// The sampling settings of one request, as in vLLM.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// 0 picks the most likely token; above 0, a random token by the softmax at this temperature.
    pub temperature: f32,
    pub max_tokens: u32,
    pub ignore_eos: bool,
    /// Makes this request's random draws repeat; the same seed, prompt and settings give the same tokens.
    pub seed: Option<u64>,
    pub output_kind: RequestOutputKind,
    /// Strings that end the request as soon as the output text contains one; the text ends before the
    /// string unless `include_stop_str_in_output` is set.
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub include_stop_str_in_output: bool,
}

/// Settings used by the scheduler and sampler. Token stops are shared across
/// batches. Text stops and output formatting belong to the front end.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingMetadata {
    pub temperature: f32,
    pub max_tokens: u32,
    pub ignore_eos: bool,
    pub stop_token_ids: Arc<[u32]>,
}

impl From<SamplingParams> for SamplingMetadata {
    fn from(params: SamplingParams) -> Self {
        Self {
            temperature: params.temperature,
            max_tokens: params.max_tokens,
            ignore_eos: params.ignore_eos,
            stop_token_ids: params.stop_token_ids.into(),
        }
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            max_tokens: 16,
            ignore_eos: false,
            seed: None,
            output_kind: RequestOutputKind::Cumulative,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            include_stop_str_in_output: false,
        }
    }
}

impl SamplingParams {
    pub(crate) fn validate(&self) -> crate::Result<()> {
        use crate::Error;

        if !self.temperature.is_finite() {
            return Err(Error::Sampling("temperature must be finite".into()));
        }
        if self.temperature < 0.0 {
            return Err(Error::Sampling(
                "temperature is below 0; use 0 for the most likely token".into(),
            ));
        }
        if self.max_tokens == 0 {
            return Err(Error::Sampling("max_tokens must be positive".into()));
        }
        if self.stop.iter().any(String::is_empty) {
            return Err(Error::Sampling(
                "stop cannot contain an empty string".into(),
            ));
        }
        Ok(())
    }
}

/// A small deterministic random generator; the same seed gives the same output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next raw state, which seeds another generator.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0
    }

    pub(crate) fn split(&mut self) -> Self {
        let mut z = self.next_u64();
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self(z)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.split().0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_deterministic_per_seed_and_uniform() {
        let mut a = Rng::new(3);
        let mut b = Rng::new(3);
        let mut below_half = 0;
        for _ in 0..1000 {
            let x = a.next_f64();
            assert_eq!(x, b.next_f64());
            assert!((0.0..1.0).contains(&x));
            below_half += usize::from(x < 0.5);
        }
        assert!((400..600).contains(&below_half), "{below_half}");
    }
}
