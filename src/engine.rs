mod block_manager;
mod context;
mod core;
mod model_runner;
mod output_processor;
mod scheduler;
mod sequence;

pub use block_manager::{CacheSpec, CacheStore, KVCacheManager};
pub use context::ForwardContext;
pub use core::{EngineCore, EngineCoreOutput, EngineCoreOutputs, EngineCoreRequest};
pub use model_runner::ModelRunner;
pub use output_processor::{
    CompletionOutput, OutputProcessor, RequestOutput, RequestOutputCollector,
};
pub use scheduler::{Scheduler, SchedulerOutput};
pub use sequence::{FinishReason, Sequence, SequenceStatus};

use crate::config::{Config, EngineConfig};
use crate::error::Result;
use crate::models::Model;
use crate::sampling::SamplingParams;
use crate::tokenizer::Tokenizer;

/// One model with its engine core and its output processor. A caller that steps the engine
/// itself adds requests with `add_request` and reads `step`; a caller that wants one request's
/// output reads the stream `generate` returns. As in vLLM v1, `step` is the only loop body.
pub struct Engine<'a> {
    core: EngineCore<'a>,
    tokenizer: Tokenizer,
    output_processor: OutputProcessor,
    /// Outputs of requests without a stream, produced by a step that a stream ran.
    unread: Vec<RequestOutput>,
    next_request_id: u64,
}

impl<'a> Engine<'a> {
    pub fn new(model: Box<dyn Model + 'a>, tokenizer: Tokenizer, config: &Config) -> Result<Self> {
        let engine_config = config.resolve(model.as_ref())?;
        Ok(Self {
            core: EngineCore::new(model, engine_config)?,
            tokenizer,
            output_processor: OutputProcessor::default(),
            unread: Vec::new(),
            next_request_id: 0,
        })
    }

    /// The settings the engine runs with, after reconciling the client's with the model.
    pub fn config(&self) -> &EngineConfig {
        self.core.config()
    }

    pub fn get_num_unfinished_requests(&self) -> usize {
        self.output_processor.get_num_unfinished_requests()
    }

    /// Whether any request is waiting or running. A caller that waits for new requests sleeps
    /// between checks instead of stepping an idle engine.
    pub fn has_requests(&self) -> bool {
        self.core.has_requests()
    }

    fn request_id(&mut self) -> u64 {
        let request_id = self.next_request_id;
        self.next_request_id += 1;
        request_id
    }

    fn check(params: &SamplingParams) -> Result<()> {
        if params.temperature < 0.0 {
            return Err(crate::error::Error::Sampling(
                "temperature is below 0; use 0 for the most likely token".into(),
            ));
        }
        Ok(())
    }

    fn encode(&self, prompt: &str) -> Result<Vec<u32>> {
        let prompt = self.tokenizer.encode(prompt)?;
        if prompt.is_empty() {
            return Err(crate::error::Error::Tokenizer(
                "the prompt encodes to no tokens".into(),
            ));
        }
        Ok(prompt)
    }

    /// Adds a request whose outputs come back from `step`.
    pub fn add_request(&mut self, prompt: &str, params: SamplingParams) -> Result<u64> {
        Self::check(&params)?;
        let request_id = self.request_id();
        let prompt_token_ids = self.encode(prompt)?;
        self.output_processor.add_request(
            request_id,
            prompt_token_ids.clone(),
            params.output_kind,
            None,
        );
        self.core.add_request(EngineCoreRequest {
            request_id,
            prompt_token_ids,
            params,
        })?;
        Ok(request_id)
    }

    /// Runs one step for every request and returns the outputs of the requests that were added
    /// with `add_request` and sampled a token in it. Requests added through `generate` get
    /// their outputs from their stream instead.
    pub fn step(&mut self) -> Result<Vec<RequestOutput>> {
        let outputs = self.core.step()?;
        let mut outputs = self
            .output_processor
            .process_outputs(&outputs, &self.tokenizer)?;
        let mut unread = std::mem::take(&mut self.unread);
        unread.append(&mut outputs);
        Ok(unread)
    }

    /// Runs a step for a stream: the outputs of the requests it did not add wait for the
    /// next `step`.
    fn step_for_stream(&mut self) -> Result<()> {
        let outputs = self.step()?;
        self.unread.extend(outputs);
        Ok(())
    }

    /// Adds a request and streams its outputs as the engine produces them, until it stops.
    /// Reading the stream steps the engine when the request has no output waiting, which
    /// moves every other request forward too.
    pub fn generate(&mut self, prompt: &str, params: SamplingParams) -> Result<Stream<'_, 'a>> {
        Self::check(&params)?;
        let request_id = self.request_id();
        let prompt_token_ids = self.encode(prompt)?;
        let queue = RequestOutputCollector::default();
        self.output_processor.add_request(
            request_id,
            prompt_token_ids.clone(),
            params.output_kind,
            Some(queue.clone()),
        );
        self.core.add_request(EngineCoreRequest {
            request_id,
            prompt_token_ids,
            params,
        })?;
        Ok(Stream {
            engine: self,
            request_id,
            collector: queue,
            finished: false,
        })
    }

    /// Adds a request and returns its only output: the one in which it stops.
    pub fn generate_all(&mut self, prompt: &str, params: SamplingParams) -> Result<RequestOutput> {
        let mut params = params;
        params.output_kind = crate::sampling::RequestOutputKind::FinalOnly;
        let mut last = None;
        for output in self.generate(prompt, params)? {
            last = Some(output?);
        }
        Ok(last.expect("a request that was added produces a final output"))
    }

    /// Takes requests out of the engine; each one's stream ends with an output that says it
    /// was aborted.
    pub fn abort(&mut self, request_ids: &[u64]) {
        self.core
            .abort_requests(&self.output_processor.abort_requests(request_ids));
    }

    /// Takes one request's output waiting from a step a stream ran, without stepping.
    pub fn output(&mut self, request_id: u64) -> Option<RequestOutput> {
        let index = self
            .unread
            .iter()
            .position(|o| o.request_id == request_id)?;
        Some(self.unread.remove(index))
    }
}

/// The outputs of one request in the order the engine produced them, as vLLM's `generate`
/// stream: what the collector holds, or one more step when it holds nothing.
pub struct Stream<'e, 'a> {
    engine: &'e mut Engine<'a>,
    request_id: u64,
    collector: RequestOutputCollector,
    finished: bool,
}

impl Iterator for Stream<'_, '_> {
    type Item = Result<RequestOutput>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        loop {
            if let Some(output) = self.collector.get_nowait() {
                self.finished = output.finished;
                return Some(Ok(output));
            }
            if !self.engine.output_processor.has_request(self.request_id) {
                // The request was aborted, or its final output was taken already.
                self.finished = true;
                return self.collector.get_nowait().map(Ok);
            }
            match self.engine.step_for_stream() {
                Err(e) => {
                    self.finished = true;
                    return Some(Err(e));
                }
                Ok(()) => continue,
            }
        }
    }
}
