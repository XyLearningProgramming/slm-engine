mod block_manager;
mod context;
mod model_runner;
mod scheduler;
mod sequence;

pub use block_manager::{CacheSpec, CacheStore, KVCacheManager};
pub use context::ForwardContext;
pub use model_runner::ModelRunner;
pub use scheduler::{Scheduler, SchedulerOutput};
pub use sequence::{FinishReason, Sequence, SequenceStatus};

use crate::config::{Config, EngineConfig};
use crate::error::Result;
use crate::models::Model;
use crate::sampling::{Rng, SamplingParams};
use crate::tokenizer::Tokenizer;

/// One model with its scheduler and caches. Each `step` reads one batch of tokens; requests
/// join and leave between steps.
pub struct Engine<'a> {
    tokenizer: Tokenizer,
    runner: ModelRunner<'a>,
    scheduler: Scheduler,
    eos_token_id: u32,
    sequences: Vec<Sequence>,
    rng: Rng,
    next_request_id: u64,
}

/// What one step produced for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestOutput {
    pub request_id: u64,
    /// Every token generated so far.
    pub token_ids: Vec<u32>,
    /// The text of those tokens.
    pub text: String,
    /// Tokens of the prompt a prefix cache hit spared this request.
    pub num_cached_tokens: usize,
    /// Set in the step in which the request stops.
    pub finish_reason: Option<FinishReason>,
}

impl<'a> Engine<'a> {
    pub fn new(model: Box<dyn Model + 'a>, tokenizer: Tokenizer, config: &Config) -> Result<Self> {
        let engine_config = config.resolve(model.as_ref())?;
        let eos_token_id = model.info().eos_token_id;
        Ok(Self {
            tokenizer,
            runner: ModelRunner::new(model, engine_config)?,
            scheduler: Scheduler::new(engine_config.scheduler),
            eos_token_id,
            sequences: Vec::new(),
            rng: Rng::new(0),
            next_request_id: 0,
        })
    }

    /// The settings the engine runs with, after reconciling the client's with the model.
    pub fn config(&self) -> &EngineConfig {
        self.runner.config()
    }

    pub fn add_request(&mut self, prompt: &str, params: SamplingParams) -> Result<u64> {
        if params.temperature < 0.0 {
            return Err(crate::error::Error::Sampling(
                "temperature is below 0; use 0 for the most likely token".into(),
            ));
        }
        let prompt = self.tokenizer.encode(prompt)?;
        if prompt.is_empty() {
            return Err(crate::error::Error::Tokenizer(
                "the prompt encodes to no tokens".into(),
            ));
        }
        if prompt.len() >= self.runner.config().scheduler.max_model_len as usize {
            return Err(crate::error::Error::Config(format!(
                "the prompt has {} tokens; max_model_len is {} and room for at least one generated token is needed",
                prompt.len(),
                self.runner.config().scheduler.max_model_len
            )));
        }
        let request_id = self.next_request_id;
        self.next_request_id += 1;
        let index = self.sequences.len();
        let mut sequence = Sequence::new(request_id, prompt, params);
        sequence.set_block_size(self.runner.cache().block_size());
        self.sequences.push(sequence);
        self.scheduler.add(index);
        Ok(request_id)
    }

    /// Reads one step and returns an output for every request that generated a token in it.
    pub fn step(&mut self) -> Result<Vec<RequestOutput>> {
        let SchedulerOutput {
            num_scheduled_tokens,
            ..
        } = self
            .scheduler
            .schedule(&mut self.sequences, self.runner.cache())?;
        if num_scheduled_tokens.is_empty() {
            if self.scheduler.is_idle() {
                return Ok(Vec::new());
            }
            return Err(crate::error::Error::Cache(
                "no request can be scheduled: one needs more cache blocks than the pool holds"
                    .into(),
            ));
        }
        let sampled = self
            .runner
            .forward(&mut self.sequences, &num_scheduled_tokens)?;
        let max_model_len = self.runner.config().scheduler.max_model_len as usize;
        let mut outputs = Vec::new();
        for (index, row) in sampled {
            let sequence = &mut self.sequences[index];
            let token = crate::layers::sampler::sample(
                self.runner.logits(row),
                &sequence.params,
                sequence.rng.as_mut().unwrap_or(&mut self.rng),
            )?;
            let stopped = !sequence.params.ignore_eos && token == self.eos_token_id;
            if !stopped {
                sequence.push(token);
            }
            let reason = if stopped {
                Some(FinishReason::Stop)
            } else if sequence.output_token_ids().len() >= sequence.params.max_tokens as usize
                || sequence.tokens() >= max_model_len
            {
                Some(FinishReason::Length)
            } else {
                None
            };
            if let Some(finish_reason) = reason {
                sequence.status = SequenceStatus::Finished(finish_reason);
                self.runner.free(sequence);
                self.scheduler.remove(index);
            }
            outputs.push(RequestOutput {
                request_id: sequence.request_id,
                token_ids: sequence.output_token_ids().to_vec(),
                text: self.tokenizer.decode(sequence.output_token_ids())?,
                num_cached_tokens: sequence.num_cached_tokens,
                finish_reason: reason,
            });
        }
        Ok(outputs)
    }

    /// Runs the engine until one request stops and returns its final output. Other requests
    /// in flight move forward in the same steps.
    pub fn generate_all(&mut self, prompt: &str, params: SamplingParams) -> Result<RequestOutput> {
        let request_id = self.add_request(prompt, params)?;
        loop {
            for output in self.step()? {
                if output.request_id == request_id && output.finish_reason.is_some() {
                    return Ok(output);
                }
            }
        }
    }

    /// Streams one request's outputs, one per step, until it stops.
    pub fn generate(&mut self, prompt: &str, params: SamplingParams) -> Result<Generate<'_, 'a>> {
        let request_id = self.add_request(prompt, params)?;
        Ok(Generate {
            engine: self,
            request_id,
            finished: false,
        })
    }
}

/// The outputs of one request, one per step, as produced by `Engine::generate`.
pub struct Generate<'e, 'a> {
    engine: &'e mut Engine<'a>,
    request_id: u64,
    finished: bool,
}

impl Iterator for Generate<'_, '_> {
    type Item = Result<RequestOutput>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        loop {
            match self.engine.step() {
                Err(e) => {
                    self.finished = true;
                    return Some(Err(e));
                }
                Ok(outputs) => {
                    if let Some(output) = outputs
                        .into_iter()
                        .find(|output| output.request_id == self.request_id)
                    {
                        self.finished |= output.finish_reason.is_some();
                        return Some(Ok(output));
                    }
                }
            }
        }
    }
}
