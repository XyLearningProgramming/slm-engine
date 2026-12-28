pub struct SamplingParams {
    pub temperature: f32,
    pub max_tokens: u32,
    pub ignore_eos: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            max_tokens: 16,
            ignore_eos: false,
        }
    }
}
