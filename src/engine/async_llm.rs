use super::core::EngineCore;
use super::core::EngineCoreClient;
use super::core::EngineCoreOutputQueue;
use super::core::EngineCoreOutputs;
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

/// The front end, as vLLM v1's `AsyncLLM`: requests go to the engine core's thread over its
/// input queue, and outputs come back on the core's output queue.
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
    max_num_queued_reqs: Option<usize>,
    max_num_queued_tokens: Option<usize>,
}

impl AsyncLLM {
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
            config: engine_config,
            memory,
            dead: None,
            tokenizer,
            output_processor: OutputProcessor::default(),
            next_request_id: 0,
            max_num_queued_reqs: config.max_num_queued_reqs,
            max_num_queued_tokens: config.max_num_queued_tokens,
        })
    }

    pub fn memory(&self) -> MemoryUsage {
        self.memory
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn get_num_unfinished_requests(&self) -> usize {
        self.output_processor.get_num_unfinished_requests()
    }

    pub fn core_thread(&self) -> Option<std::thread::ThreadId> {
        self.core.as_ref().map(EngineCoreClient::thread)
    }

    /// Why the engine core stopped, when it stopped before it was shut down.
    pub fn errored(&self) -> Option<&str> {
        self.dead.as_deref()
    }

    fn check_admission(&self, prompt_tokens: usize) -> Result<()> {
        if self
            .max_num_queued_reqs
            .is_some_and(|max| self.get_num_unfinished_requests() >= max)
        {
            return Err(Error::Config("max_num_queued_reqs exceeded".into()));
        }
        if self.max_num_queued_tokens.is_some_and(|max| {
            self.output_processor
                .get_num_queued_tokens()
                .saturating_add(prompt_tokens)
                > max
        }) {
            return Err(Error::Config("max_num_queued_tokens exceeded".into()));
        }
        Ok(())
    }

    fn request_id(&mut self) -> u64 {
        let request_id = self.next_request_id;
        self.next_request_id += 1;
        request_id
    }

    /// Adds a request and returns where its outputs arrive; read them with `get` or with the
    /// collector's `get_nowait`.
    pub fn add_request(
        &mut self,
        prompt: &str,
        params: SamplingParams,
    ) -> Result<RequestOutputCollector> {
        if let Some(cause) = &self.dead {
            return Err(Error::Engine(cause.clone()));
        }
        let prompt_token_ids = self.tokenizer.encode(prompt)?;
        self.check_admission(prompt_token_ids.len())?;
        let request_id = self.request_id();
        let core = self
            .core
            .as_ref()
            .ok_or_else(|| Error::Engine("the engine core stopped".into()))?;
        if let Err(error) = core.add_request(EngineCoreRequest {
            request_id,
            prompt_token_ids: prompt_token_ids.clone(),
            params: params.clone(),
        }) {
            if matches!(error, Error::Engine(_)) {
                return Err(self.stop(error));
            }
            return Err(error);
        }
        let collector = RequestOutputCollector::new(request_id);
        self.output_processor.add_request(
            request_id,
            prompt_token_ids,
            &params,
            Some(collector.clone()),
        );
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
            if let Some(output) = collector.try_get_nowait()? {
                return Ok(output);
            }
            if let Some(cause) = &self.dead {
                return Err(Error::Engine(cause.clone()));
            }
            if !self.output_processor.has_request(collector.request_id()) {
                return Err(Error::Engine("the request has no more outputs".into()));
            }
            self.wait_for_outputs()?;
        }
    }

    fn dispatch(&mut self, outputs: Result<EngineCoreOutputs>) -> Result<()> {
        let outputs = outputs?;
        let processed = self
            .output_processor
            .process_outputs(&outputs, &self.tokenizer)?;
        if let Some(core) = &self.core {
            core.abort_requests(&processed.reqs_to_abort)?;
        }
        Ok(())
    }

    fn wait_for_outputs(&mut self) -> Result<()> {
        let outputs = self
            .outputs
            .recv()
            .unwrap_or_else(|_| Err(Error::Engine("the engine core disconnected".into())));
        self.dispatch(outputs).map_err(|e| self.stop(e))
    }

    pub fn process_outputs(&mut self) -> Result<usize> {
        let mut steps = 0;
        loop {
            match self.outputs.try_recv() {
                Ok(outputs) => {
                    self.dispatch(outputs).map_err(|e| self.stop(e))?;
                    steps += 1;
                }
                Err(TryRecvError::Empty) => return Ok(steps),
                Err(TryRecvError::Disconnected) => {
                    return Err(self.stop(Error::Engine("the engine core disconnected".into())));
                }
            }
        }
    }

    fn stop(&mut self, error: Error) -> Error {
        if let Some(cause) = &self.dead {
            return Error::Engine(cause.clone());
        }
        let cause = self.join().and_then(Result::err).unwrap_or(error);
        let message = cause.to_string();
        self.output_processor.propagate_error(&message);
        self.dead = Some(message);
        cause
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

    /// Each request's reader gets a final output that says it was aborted.
    pub fn abort(&mut self, request_ids: &[u64]) {
        let aborted = self.output_processor.abort_requests(request_ids);
        if let Some(core) = &self.core
            && let Err(e) = core.abort_requests(&aborted)
        {
            self.stop(e);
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
/// stream: what the collector holds, or the engine's next step.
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
        let output = self.llm.get(&self.collector);
        self.finished = !matches!(&output, Ok(o) if !o.finished);
        Some(output)
    }
}

impl Drop for Generate<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.llm.abort(&[self.collector.request_id()]);
        }
    }
}

/// Estimate of the named buffers only. Excludes tokenizer, queues, temporary allocations,
/// the runtime allowance and data held by an optional connector.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CacheSpec;
    use crate::engine::CacheStore;
    use crate::engine::ForwardContext;
    use crate::engine::StopReason;
    use crate::models::ModelInfo;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::Receiver;
    use std::sync::mpsc::Sender;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    struct Mock {
        fail: Option<Receiver<()>>,
        /// The 1-based forward this model holds until its release arrives.
        hold: Option<(usize, Sender<()>, Receiver<()>)>,
        forwards: Arc<AtomicUsize>,
    }

    impl Model for Mock {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                context_length: 16,
                eos_token_id: 2,
                vocab_size: 3,
                step_bytes_per_token: 8,
                model_bytes: 0,
            }
        }

        fn cache_specs(&self) -> Vec<CacheSpec> {
            vec![CacheSpec::FullAttention {
                layers: 1,
                kv_heads: 1,
                head_dim: 128,
            }]
        }

        fn forward(&mut self, _: &ForwardContext, _: &mut CacheStore<'_>, logits: &mut [f32]) {
            let forward = self.forwards.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some(fail) = self.fail.take() {
                fail.recv_timeout(Duration::from_secs(5)).unwrap();
                panic!("simulated executor failure");
            }
            if self.hold.as_ref().is_some_and(|(at, ..)| *at == forward) {
                let (.., started, release) = self.hold.take().unwrap();
                started.send(()).unwrap();
                release.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            for row in logits.as_chunks_mut::<3>().0.iter_mut() {
                row[0] = 1.0;
            }
        }
    }

    fn mock() -> Mock {
        Mock {
            fail: None,
            hold: None,
            forwards: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn failing(wait: Receiver<()>) -> Mock {
        Mock {
            fail: Some(wait),
            hold: None,
            forwards: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn engine(mock: Mock) -> AsyncLLM {
        AsyncLLM::new(
            Box::new(mock),
            Tokenizer::test_vocab(),
            &Config {
                max_num_queued_reqs: Some(2),
                max_num_queued_tokens: Some(3),
                memory_limit_bytes: Some(80 << 20),
                max_num_batched_tokens: Some(8),
                num_threads: Some(1),
                ..Config::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn every_collector_observes_executor_failure() {
        let (fail, wait) = channel();
        let mut llm = engine(failing(wait));
        let a = llm.add_request("a", SamplingParams::default()).unwrap();
        let b = llm.add_request("b", SamplingParams::default()).unwrap();
        fail.send(()).unwrap();
        let error = llm.get(&a).unwrap_err().to_string();
        assert!(error.contains("executor"), "{error}");
        assert!(llm.get(&b).unwrap_err().to_string().contains(&error));
        assert!(llm.add_request("a", SamplingParams::default()).is_err());
        assert_eq!(llm.get_num_unfinished_requests(), 0);
        assert!(llm.errored().is_some());
    }

    #[test]
    fn an_overlong_prompt_is_rejected_and_the_engine_keeps_serving() {
        let mut llm = AsyncLLM::new(
            Box::new(mock()),
            Tokenizer::test_vocab(),
            &Config {
                memory_limit_bytes: Some(80 << 20),
                max_num_batched_tokens: Some(8),
                num_threads: Some(1),
                ..Config::default()
            },
        )
        .unwrap();
        let params = SamplingParams {
            max_tokens: 2,
            ..SamplingParams::default()
        };
        assert!(llm.add_request(&"a".repeat(20), params.clone()).is_err());
        assert_eq!(llm.get_num_unfinished_requests(), 0);
        assert!(llm.generate_all("ab", params).unwrap().finished);
        assert!(llm.errored().is_none());
    }

    #[test]
    fn a_stopped_request_drains_only_the_batches_already_submitted() {
        let (started, wait) = channel();
        let (release, held) = channel();
        let model = Mock {
            hold: Some((3, started, held)),
            ..mock()
        };
        let forwards = model.forwards.clone();
        let mut llm = engine(model);
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 50,
            stop: vec!["aa".into()],
            ..SamplingParams::default()
        };
        let output = llm.generate_all("b", params).unwrap();
        assert!(output.finished);
        assert_eq!(
            output.outputs[0].stop_reason,
            Some(StopReason::String("aa".into()))
        );
        // The abort left while the third forward is held; at most the two batches already
        // submitted (the held one and the one behind it) still run.
        wait.recv_timeout(Duration::from_secs(5)).unwrap();
        release.send(()).unwrap();
        drop(llm);
        let count = forwards.load(Ordering::SeqCst);
        assert!(
            (3..=4).contains(&count),
            "{count} forwards after a stop string"
        );
    }

    #[test]
    fn admission_stops_and_dropped_streams_release_their_requests() {
        let mut llm = engine(mock());
        let params = SamplingParams {
            temperature: 0.0,
            stop: vec!["aa".into()],
            ..SamplingParams::default()
        };
        let a = llm.add_request("ab", params.clone()).unwrap();
        assert!(llm.add_request("ab", params.clone()).is_err());
        let b = llm.add_request("b", params.clone()).unwrap();
        assert!(llm.add_request("a", params.clone()).is_err());
        for reader in [a, b] {
            loop {
                let output = llm.get(&reader).unwrap();
                assert!(output.outputs[0].text.is_empty());
                if output.finished {
                    assert_eq!(
                        output.outputs[0].stop_reason,
                        Some(StopReason::String("aa".into()))
                    );
                    break;
                }
            }
        }
        let mut stream = llm.generate("c", params).unwrap();
        assert!(!stream.next().unwrap().unwrap().finished);
        drop(stream);
        assert_eq!(llm.get_num_unfinished_requests(), 0);
        assert!(
            llm.generate_all("a", SamplingParams::default())
                .unwrap()
                .finished
        );
    }
}
