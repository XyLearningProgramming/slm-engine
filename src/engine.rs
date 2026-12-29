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
pub use sequence::{FinishReason, Sequence, SequenceStatus, StopReason};

use crate::config::{Config, EngineConfig};
use crate::error::Result;
use crate::models::Model;
use crate::sampling::SamplingParams;
use crate::tokenizer::Tokenizer;
use std::sync::mpsc::Receiver;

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
        self.output_processor
            .add_request(request_id, prompt_token_ids.clone(), &params, None);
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
            &params,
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

    /// Runs `step_with_batch_queue` until the request queue closes and the last request
    /// finished, giving each step's outputs to `on_outputs`.
    pub fn run_busy_loop(
        &mut self,
        requests: &Receiver<EngineRequest>,
        mut on_outputs: impl FnMut(Result<Vec<RequestOutput>>),
    ) -> Result<()> {
        loop {
            let outputs = self.step_with_batch_queue(requests)?;
            if outputs.is_empty() && !self.core.has_requests() {
                return Ok(());
            }
            if !outputs.is_empty() {
                on_outputs(Ok(outputs));
            }
        }
    }

    /// Takes requests out of the engine; each one's stream ends with an output that says it
    /// was aborted.
    pub fn abort(&mut self, request_ids: &[u64]) {
        self.core
            .abort_requests(&self.output_processor.abort_requests(request_ids));
    }

    /// Adds every request waiting on the queue. When `block` is set and nothing has arrived
    /// yet, waits for one; returns whether the queue is still open.
    fn take_requests(&mut self, requests: &Receiver<EngineRequest>, block: bool) -> Result<bool> {
        if block {
            match requests.recv() {
                Err(_) => return Ok(false),
                Ok(request) => {
                    self.add_request(&request.prompt, request.params)?;
                }
            }
        }
        while let Ok(request) = requests.try_recv() {
            self.add_request(&request.prompt, request.params)?;
        }
        Ok(true)
    }

    /// One turn of the loop around `step`, as vLLM v1 runs its engine core: every request that
    /// has arrived on `requests` is added, then one step runs and its outputs are returned.
    /// When nothing is waiting or running, the call waits on the queue for the first request
    /// instead of stepping an idle engine; while requests run, no request waits to be added
    /// and no step is delayed. A closed queue with nothing left to run returns nothing.
    pub fn step_with_batch_queue(
        &mut self,
        requests: &Receiver<EngineRequest>,
    ) -> Result<Vec<RequestOutput>> {
        if !self.core.has_requests() && !self.take_requests(requests, true)? {
            return Ok(Vec::new());
        }
        self.take_requests(requests, false)?;
        self.step()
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

/// A request as a caller sends it over a queue from any thread: its text and sampling settings.
#[derive(Debug, Clone)]
pub struct EngineRequest {
    pub prompt: String,
    pub params: SamplingParams,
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
