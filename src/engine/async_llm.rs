use super::core::EngineCore;
use super::core::EngineCoreClient;
use super::core::EngineCoreOutputQueue;
use super::core::EngineCoreRequest;
use super::output_processor::OutputProcessor;
use super::output_processor::RequestOutput;
use super::output_processor::RequestOutputCollector;
use crate::config::Config;
use crate::config::EngineConfig;
use crate::error::Error;
use crate::error::Result;
use crate::models::Model;
use crate::sampling::RequestOutputKind;
use crate::sampling::SamplingParams;
use crate::tokenizer::Tokenizer;
use std::sync::mpsc::TryRecvError;

/// The front end, as vLLM v1's `AsyncLLM`. Requests go to the engine core's thread over its
/// input queue; the core steps as fast as it has work and waits on its queue when idle. Outputs
/// come back on the core's output queue and are turned into each request's outputs here.
pub struct AsyncLLM {
    core: Option<EngineCoreClient>,
    outputs: EngineCoreOutputQueue,
    thread: Option<std::thread::JoinHandle<Result<()>>>,
    config: EngineConfig,
    memory: MemoryUsage,
    dead: Option<String>,
    tokenizer: Tokenizer,
    output_processor: OutputProcessor,
    next_request_id: u64,
}

impl AsyncLLM {
    /// Loads the model into an engine core on its own thread.
    pub fn new(model: Box<dyn Model>, tokenizer: Tokenizer, config: &Config) -> Result<Self> {
        let engine_config = config.resolve(model.as_ref())?;
        let memory = MemoryUsage {
            model_bytes: model.info().model_bytes,
            cache_bytes: (engine_config.cache.num_blocks * engine_config.cache.bytes_per_block)
                as u64,
            step_bytes: (engine_config.scheduler.max_num_batched_tokens
                * model.info().step_bytes_per_token
                + engine_config.scheduler.max_num_seqs * model.info().vocab_size as usize * 4)
                as u64,
        };
        let (core, outputs, thread) = EngineCore::start(model, engine_config.clone())?;
        Ok(Self {
            core: Some(core),
            outputs,
            thread: Some(thread),
            config: engine_config.clone(),
            memory,
            dead: None,
            tokenizer,
            output_processor: OutputProcessor::default(),
            next_request_id: 0,
        })
    }

    /// What the engine holds in memory, in bytes.
    pub fn memory(&self) -> MemoryUsage {
        self.memory
    }

    /// The settings the engine runs with, after reconciling the client's with the model.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn get_num_unfinished_requests(&self) -> usize {
        self.output_processor.get_num_unfinished_requests()
    }

    /// The id of the thread the engine core runs on.
    pub fn core_thread(&self) -> Option<std::thread::ThreadId> {
        self.core.as_ref().map(EngineCoreClient::thread)
    }

    /// Why the engine core stopped, when it stopped before it was shut down.
    pub fn errored(&self) -> Option<&str> {
        self.dead.as_deref()
    }

    fn request_id(&mut self) -> u64 {
        let request_id = self.next_request_id;
        self.next_request_id += 1;
        request_id
    }

    fn check(params: &SamplingParams) -> Result<()> {
        if params.temperature < 0.0 {
            return Err(Error::Sampling(
                "temperature is below 0; use 0 for the most likely token".into(),
            ));
        }
        Ok(())
    }

    fn encode(&self, prompt: &str) -> Result<Vec<u32>> {
        let prompt = self.tokenizer.encode(prompt)?;
        if prompt.is_empty() {
            return Err(Error::Tokenizer("the prompt encodes to no tokens".into()));
        }
        Ok(prompt)
    }

    /// Adds a request and returns where its outputs arrive. Read them with `get`, or block on
    /// each with the collector's `get_nowait` after `step`.
    pub fn add_request(
        &mut self,
        prompt: &str,
        params: SamplingParams,
    ) -> Result<RequestOutputCollector> {
        Self::check(&params)?;
        let request_id = self.request_id();
        let prompt_token_ids = self.encode(prompt)?;
        let collector = RequestOutputCollector::new(request_id);
        self.output_processor.add_request(
            request_id,
            prompt_token_ids.clone(),
            &params,
            Some(collector.clone()),
        );
        if let Some(core) = &self.core {
            core.add_request(EngineCoreRequest {
                request_id,
                prompt_token_ids,
                params,
            });
        }
        Ok(collector)
    }

    /// Adds a request and streams its outputs as the engine produces them until it stops.
    pub fn generate(&mut self, prompt: &str, params: SamplingParams) -> Result<Generate<'_>> {
        let collector = self.add_request(prompt, params)?;
        Ok(Generate {
            llm: self,
            collector,
            finished: false,
        })
    }

    /// Adds a request and returns its only output: the one in which it stops.
    pub fn generate_all(&mut self, prompt: &str, params: SamplingParams) -> Result<RequestOutput> {
        let mut params = params;
        params.output_kind = RequestOutputKind::FinalOnly;
        let mut last = None;
        for output in self.generate(prompt, params)? {
            last = Some(output?);
        }
        Ok(last.expect("a request that was added produces a final output"))
    }

    /// Takes one request's next output, running the engine until it has one.
    pub fn get(&mut self, collector: &RequestOutputCollector) -> Result<RequestOutput> {
        loop {
            if let Some(output) = collector.get_nowait() {
                return Ok(output);
            }
            if self.core.is_none() {
                return Err(Error::Engine(
                    "the engine core is no longer running for this request".into(),
                ));
            }
            self.wait_for_outputs()?;
        }
    }

    /// Waits for the engine core's next step and turns its outputs into request outputs,
    /// as the front end's output handler waits on the core's output queue. Returns false
    /// when the core stopped.
    fn wait_for_outputs(&mut self) -> Result<bool> {
        match self.outputs.recv() {
            Ok(Ok(outputs)) => {
                self.output_processor
                    .process_outputs(&outputs, &self.tokenizer)?;
                Ok(true)
            }
            Ok(Err(e)) => {
                self.stop(e.to_string());
                Err(e)
            }
            Err(_) => match self.join() {
                Some(Err(e)) => Err(e),
                _ => Ok(false),
            },
        }
    }

    /// Turns everything the core has produced since the call before into request outputs,
    /// without waiting, as the front end's output handler does between waits; returns how
    /// many steps that was.
    pub fn process_outputs(&mut self) -> Result<usize> {
        let mut steps = 0;
        loop {
            match self.outputs.try_recv() {
                Ok(Ok(outputs)) => {
                    self.output_processor
                        .process_outputs(&outputs, &self.tokenizer)?;
                    steps += 1;
                }
                Ok(Err(e)) => {
                    self.stop(e.to_string());
                    return Err(e);
                }
                Err(TryRecvError::Empty) => return Ok(steps),
                Err(TryRecvError::Disconnected) => {
                    return match self.join() {
                        Some(Err(e)) => Err(e),
                        _ => Ok(steps),
                    };
                }
            }
        }
    }

    fn stop(&mut self, error: String) {
        if self.dead.is_none() {
            self.dead = Some(error);
        }
        self.join();
    }

    /// Waits for the core's thread to end and returns how it ended, once.
    fn join(&mut self) -> Option<Result<()>> {
        let thread = self.thread.take()?;
        let core = self.core.take();
        drop(core);
        Some(
            thread
                .join()
                .unwrap_or_else(|_| Err(Error::Engine("the engine core panicked".into()))),
        )
    }

    /// Takes requests out of the engine; each one's reader gets a final output that says it
    /// was aborted.
    pub fn abort(&mut self, request_ids: &[u64]) {
        let aborted = self.output_processor.abort_requests(request_ids);
        if let Some(core) = &self.core {
            core.abort_requests(&aborted);
        }
    }
}

impl Drop for AsyncLLM {
    fn drop(&mut self) {
        // Closing the input queue ends the core's loop once its last request finished.
        self.core.take();
        self.join();
    }
}

/// The outputs of one request in the order the engine produced them, as vLLM's `generate`
/// stream: what the collector holds, or the engine's next step when it holds nothing.
pub struct Generate<'e> {
    llm: &'e mut AsyncLLM,
    collector: RequestOutputCollector,
    finished: bool,
}

impl Iterator for Generate<'_> {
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
            if let Some(why) = &self.llm.dead {
                self.finished = true;
                return Some(Err(Error::Engine(why.clone())));
            }
            match self.llm.wait_for_outputs() {
                Err(e) => {
                    self.finished = true;
                    return Some(Err(e));
                }
                Ok(true) => continue,
                Ok(false) => {
                    // The core finished the request before this output was read.
                    if let Some(output) = self.collector.get_nowait() {
                        self.finished = output.finished;
                        return Some(Ok(output));
                    }
                    self.finished = true;
                    return Some(Err(Error::Engine(
                        "the engine core stopped before the request finished".into(),
                    )));
                }
            }
        }
    }
}

/// What the engine holds in memory while it runs, in bytes: the model's weights in one
/// read-only memory map, the cache pool of blocks that every sequence's keys, values and
/// state share, and the step buffers that one step of the token budget fills. A host checks
/// the total against the memory its process may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryUsage {
    pub model_bytes: u64,
    pub cache_bytes: u64,
    pub step_bytes: u64,
}

impl MemoryUsage {
    pub fn total_bytes(&self) -> u64 {
        self.model_bytes + self.cache_bytes + self.step_bytes
    }
}
