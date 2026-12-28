use crate::error::{Error, Result};
use crate::sampling::SamplingParams;

pub fn sample(logits: &[f32], params: &SamplingParams) -> Result<u32> {
    if params.temperature > 0.0 {
        // TODO(Phase 3): sampling with temperature above 0.
        return Err(Error::Sampling(
            "temperature above 0 is built in Phase 3; this phase samples greedily".into(),
        ));
    }
    assert!(!logits.is_empty());
    let mut best = 0;
    let mut best_logit = f32::NEG_INFINITY;
    for (i, &logit) in logits.iter().enumerate() {
        if logit > best_logit {
            best = i;
            best_logit = logit;
        }
    }
    Ok(best as u32)
}
