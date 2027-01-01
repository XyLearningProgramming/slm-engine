use std::collections::HashSet;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::Sender;
use std::sync::mpsc::TryRecvError;
use std::thread::JoinHandle;
use std::thread::ThreadId;
use std::time::Duration;
use std::time::Instant;

use crate::config::EngineConfig;
use crate::error::Error;
use crate::error::Result;
use crate::kernels::timing::KernelTimes;
use crate::logging::raise_level;
use crate::metrics::FinishedRequestStats;
use crate::metrics::IterationStats;
use crate::metrics::LoggingStatLogger;
use crate::metrics::Metrics;
use crate::metrics::PrefixCacheStats;
use crate::metrics::RequestTimings;
use crate::metrics::SchedulerStats;
use crate::metrics::StatLogger;
use crate::models::Model;
use crate::sampling::Rng;
use crate::sampling::SamplingParams;
use log::debug;

use super::KVCacheManager;
use super::kv_connector::SchedulerConnector;
use super::kv_connector::build;
use super::model_runner::Batch;
use super::model_runner::ExecutorOutput;
use super::model_runner::ModelRunner;
use super::scheduler::BatchEntry;
use super::scheduler::MAX_CONCURRENT_BATCHES;
use super::scheduler::Scheduler;
use super::sequence::FinishReason;
use super::sequence::Sequence;
use super::sequence::SequenceStatus;
use super::sequence::StopReason;

const NO_REQUEST_FITS: &str =
    "no request can be scheduled: one needs more cache blocks than the pool holds";

pub struct EngineCoreRequest {
    pub request_id: u64,
    pub prompt_token_ids: Vec<u32>,
    pub params: SamplingParams,
    /// When the request reached the engine; the front end stamps it on the caller's thread.
    pub arrival: Instant,
}

#[derive(Clone)]
struct Admission {
    live: Arc<Mutex<HashSet<u64>>>,
    vocab_size: u32,
    max_model_len: usize,
}

impl Admission {
    fn new(runner: &ModelRunner) -> Self {
        Self {
            live: Arc::default(),
            vocab_size: runner.info().vocab_size,
            max_model_len: runner.config().scheduler.max_model_len as usize,
        }
    }

    fn reserve(&self, request: &EngineCoreRequest) -> Result<()> {
        request.params.validate()?;
        let prompt = &request.prompt_token_ids;
        if prompt.is_empty() {
            return Err(Error::Tokenizer("the prompt encodes to no tokens".into()));
        }
        if prompt.len() >= self.max_model_len {
            return Err(Error::Config(format!(
                "the prompt has {} tokens; max_model_len is {} and room for at least one generated token is needed",
                prompt.len(),
                self.max_model_len
            )));
        }
        if prompt
            .iter()
            .chain(&request.params.stop_token_ids)
            .any(|&id| id >= self.vocab_size)
        {
            return Err(Error::Tokenizer("token id outside the vocabulary".into()));
        }
        if !self.live.lock().unwrap().insert(request.request_id) {
            return Err(Error::Config("duplicate live request id".into()));
        }
        Ok(())
    }

    fn release(&self, id: u64) -> bool {
        self.live.lock().unwrap().remove(&id)
    }
}

pub enum EngineCoreMessage {
    Add(EngineCoreRequest),
    Abort(Vec<u64>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineCoreOutput {
    pub request_id: u64,
    pub new_token_ids: Vec<u32>,
    pub finish_reason: Option<FinishReason>,
    pub stop_reason: Option<StopReason>,
    /// Prompt tokens a prefix cache hit spared the request; reported once its prompt is read.
    pub num_cached_tokens: usize,
    /// The request's timings so far, as vLLM's output carries them.
    pub timings: RequestTimings,
}

impl EngineCoreOutput {
    pub fn finished(&self) -> bool {
        self.finish_reason.is_some()
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct EngineCoreOutputs {
    pub outputs: Vec<EngineCoreOutput>,
}

/// The handle on the engine core from other threads, as vLLM's `EngineCoreClient`.
#[derive(Clone)]
pub struct EngineCoreClient {
    input: Sender<EngineCoreMessage>,
    admission: Admission,
    metrics: Arc<Metrics>,
    thread: ThreadId,
}

impl EngineCoreClient {
    /// Queues a request for the core.
    pub fn add_request(&self, request: EngineCoreRequest) -> Result<()> {
        self.admission.reserve(&request)?;
        let id = request.request_id;
        self.input
            .send(EngineCoreMessage::Add(request))
            .map_err(|_| {
                self.admission.release(id);
                Error::Engine("the engine core stopped".into())
            })
    }

    pub fn abort_requests(&self, request_ids: &[u64]) -> Result<()> {
        if !request_ids.is_empty() {
            self.input
                .send(EngineCoreMessage::Abort(request_ids.to_vec()))
                .map_err(|_| Error::Engine("the engine core stopped".into()))?;
        }
        Ok(())
    }

    /// The id of the thread the core runs on.
    pub fn thread(&self) -> ThreadId {
        self.thread
    }

    /// The engine's metrics, which the core records on its own thread.
    pub fn metrics(&self) -> Arc<Metrics> {
        self.metrics.clone()
    }
}

/// The queue the engine core pushes each step's outputs onto.
pub type EngineCoreOutputQueue = Receiver<Result<EngineCoreOutputs>>;

/// How batches reach the model: on the calling thread, or over a queue to an executor thread
/// that owns the model, as vLLM v1's core hands each batch to its worker.
enum Execute {
    Inline {
        runner: Box<ModelRunner>,
        pending: Option<ExecutorOutput>,
    },
    Threaded {
        /// The batch queue; dropping it ends the executor's loop.
        batches: Option<Sender<Batch>>,
        outputs: Receiver<Result<ExecutorOutput>>,
        thread: Option<JoinHandle<Result<()>>>,
        bytes: usize,
    },
}

impl Execute {
    fn submit(&mut self, batch: Batch) -> Result<()> {
        match self {
            Execute::Inline { runner, pending } => {
                *pending = Some(runner.execute(&batch)?);
                Ok(())
            }
            Execute::Threaded { batches, .. } => batches
                .as_ref()
                .expect("the batch queue is open while the core lives")
                .send(batch)
                .map_err(|_| Error::Engine("the executor thread stopped".into())),
        }
    }

    fn take(&mut self) -> Result<ExecutorOutput> {
        match self {
            Execute::Inline { pending, .. } => Ok(pending
                .take()
                .expect("a batch was submitted before it was taken")),
            Execute::Threaded { outputs, .. } => outputs
                .recv()
                .map_err(|_| Error::Engine("the executor thread stopped".into()))?,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Execute::Inline { runner, .. } => runner.bytes(),
            Execute::Threaded { bytes, .. } => *bytes,
        }
    }
}

/// The scheduler, the cache manager and the sampler, stepping over every request, as in vLLM v1.
/// Built in process, `step` runs each batch on the calling thread; started on its own thread,
/// the core hands each batch to the executor thread and may prepare the next step while the
/// model runs.
pub struct EngineCore {
    execute: Execute,
    cache: KVCacheManager,
    scheduler: Scheduler,
    config: EngineConfig,
    metrics: Arc<Metrics>,
    loggers: Vec<Box<dyn StatLogger>>,
    /// The prefix-cache lookups admitted since the last booked step, which the scheduler
    /// reports at admission.
    prefix_cache_stats: PrefixCacheStats,
    sequences: Vec<Sequence>,
    /// Indices of finished sequences whose slot the next request takes.
    free_slots: Vec<usize>,
    rng: Rng,
    input: Receiver<EngineCoreMessage>,
    input_closed: bool,
    admission: Admission,
    next_batch_id: u64,
    /// The entries and scheduling duration of each batch in flight, oldest first, matched by batch id.
    in_flight: VecDeque<(u64, Vec<BatchEntry>, Duration)>,
    connector: Box<dyn SchedulerConnector>,
}

impl Drop for EngineCore {
    fn drop(&mut self) {
        // Dropping the batch queue ends the executor's loop; waiting for it makes sure the
        // model and the cache bytes are released before the core is gone.
        if let Execute::Threaded {
            batches, thread, ..
        } = &mut self.execute
        {
            batches.take();
            if let Some(thread) = thread.take() {
                let _ = thread.join();
            }
        }
    }
}

impl EngineCore {
    /// Builds the core in process: `step` runs each batch on the calling thread.
    pub fn new(model: Box<dyn Model>, config: EngineConfig) -> Result<Self> {
        raise_level(config.log_level);
        let scheduler = Scheduler::new(config.scheduler);
        let (scheduler_side, worker) = build(&config)?;
        let (_input, receiver) = std::sync::mpsc::channel();
        let metrics = Arc::new(Metrics::new(
            model.info().name,
            config.metrics_prefix.clone(),
        ));
        let loggers = stat_loggers(&metrics, model.info().name, &config);
        let (cache, runner) = ModelRunner::new(model, config.clone(), Some(worker))?;
        let admission = Admission::new(&runner);
        let mut connector = scheduler_side;
        connector.bind_cache_layout(
            cache.num_state_groups(),
            cache.blocks_per_page(),
            cache.block_size(),
        );
        Ok(Self {
            execute: Execute::Inline {
                runner: Box::new(runner),
                pending: None,
            },
            cache,
            scheduler,
            config,
            metrics,
            loggers,
            prefix_cache_stats: PrefixCacheStats::default(),
            sequences: Vec::new(),
            free_slots: Vec::new(),
            rng: Rng::new(0),
            input: receiver,
            input_closed: false,
            admission,
            next_batch_id: 0,
            in_flight: VecDeque::new(),
            connector,
        })
    }

    /// Starts the core on its own thread, with an executor thread that runs the model, and returns
    /// the handle on it, the queue of its outputs and its thread. The core keeps running until every
    /// handle on it is dropped and its last request finished.
    pub fn start(
        model: Box<dyn Model>,
        config: EngineConfig,
    ) -> Result<(
        EngineCoreClient,
        EngineCoreOutputQueue,
        JoinHandle<Result<()>>,
    )> {
        let (output, outputs) = std::sync::mpsc::channel();
        let (client, thread) =
            Self::start_with_output(model, config, move |step| Self::send_output(&output, step))?;
        Ok((client, outputs, thread))
    }

    /// The front end may consume completed steps directly and return requests
    /// to abort before scheduling again. Other callers receive the raw queue.
    pub(super) fn start_with_output(
        model: Box<dyn Model>,
        config: EngineConfig,
        mut handle: impl FnMut(Result<EngineCoreOutputs>) -> Result<Vec<u64>> + Send + 'static,
    ) -> Result<(EngineCoreClient, JoinHandle<Result<()>>)> {
        raise_level(config.log_level);
        let scheduler = Scheduler::new(config.scheduler);
        let (scheduler_side, worker) = build(&config)?;
        let (input, receiver) = std::sync::mpsc::channel();
        let metrics = Arc::new(Metrics::new(
            model.info().name,
            config.metrics_prefix.clone(),
        ));
        let loggers = stat_loggers(&metrics, model.info().name, &config);
        let (cache, runner) = ModelRunner::new(model, config.clone(), Some(worker))?;
        let admission = Admission::new(&runner);
        let bytes = runner.bytes();
        let (batches, batch_queue) = std::sync::mpsc::channel::<Batch>();
        let (executor_outputs, executor_queue) = std::sync::mpsc::channel();
        let executor = std::thread::Builder::new()
            .name("slm-executor".into())
            .spawn(move || {
                let mut runner = runner;
                for batch in batch_queue {
                    if executor_outputs.send(runner.execute(&batch)).is_err() {
                        break;
                    }
                }
                Ok(())
            })?;
        let mut connector = scheduler_side;
        connector.bind_cache_layout(
            cache.num_state_groups(),
            cache.blocks_per_page(),
            cache.block_size(),
        );
        let mut core = EngineCore {
            execute: Execute::Threaded {
                batches: Some(batches),
                outputs: executor_queue,
                thread: Some(executor),
                bytes,
            },
            cache,
            scheduler,
            config,
            metrics: metrics.clone(),
            loggers,
            prefix_cache_stats: PrefixCacheStats::default(),
            sequences: Vec::new(),
            free_slots: Vec::new(),
            rng: Rng::new(0),
            input: receiver,
            input_closed: false,
            admission: admission.clone(),
            next_batch_id: 0,
            in_flight: VecDeque::new(),
            connector,
        };
        let thread = std::thread::Builder::new()
            .name("slm-engine-core".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    core.run_with_output(|step| handle(Ok(step)))
                }))
                .unwrap_or_else(|_| Err(Error::Engine("the engine core panicked".into())));
                if let Err(e) = &result {
                    let _ = handle(Err(Error::Engine(e.to_string())));
                }
                result
            })?;
        let client = EngineCoreClient {
            input,
            admission,
            metrics,
            thread: thread.thread().id(),
        };
        Ok((client, thread))
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// The engine's metrics, which this core records.
    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }

    /// How many stat loggers the engine records with: the Prometheus metrics always, the
    /// periodic summary line only at debug level.
    #[doc(hidden)]
    pub fn num_stat_loggers(&self) -> usize {
        self.loggers.len()
    }

    pub fn cache_bytes(&self) -> usize {
        self.execute.bytes()
    }

    pub fn has_requests(&self) -> bool {
        !self.scheduler.is_idle()
            || !self.in_flight.is_empty()
            || self.connector.has_pending_saves()
    }

    fn next_rng(&mut self, request: &EngineCoreRequest) -> Rng {
        request
            .params
            .seed
            .map(Rng::new)
            .unwrap_or_else(|| self.rng.split())
    }

    pub fn add_request(&mut self, request: EngineCoreRequest) -> Result<()> {
        self.admission.reserve(&request)?;
        let mut request = request;
        // A direct caller has no front end to stamp the arrival, so the core does.
        request.arrival = Instant::now();
        self.enqueue(request);
        Ok(())
    }

    fn enqueue(&mut self, request: EngineCoreRequest) {
        let queued = Instant::now();
        let rng = self.next_rng(&request);
        let mut sequence = Sequence::new(
            request.request_id,
            request.prompt_token_ids,
            request.params,
            rng,
        );
        sequence.arrival = request.arrival;
        sequence.queued = queued;
        sequence.set_block_size(self.cache.block_size());
        let index = match self.free_slots.pop() {
            Some(index) => {
                self.sequences[index] = sequence;
                index
            }
            None => {
                self.sequences.push(sequence);
                self.sequences.len() - 1
            }
        };
        self.scheduler.add(index);
    }

    /// Requests taken out keep their blocks until no step in flight reads them.
    pub fn abort_requests(&mut self, request_ids: &[u64]) {
        self.end_requests(request_ids, FinishReason::Aborted);
    }

    /// Ends requests before their own length: a user abort or a front-end finish, which the
    /// front end books as `Stop`, as vLLM's front end records its stop strings.
    fn end_requests(&mut self, request_ids: &[u64], reason: FinishReason) {
        let finish = Instant::now();
        let mut finished_requests = Vec::new();
        for index in 0..self.sequences.len() {
            if !request_ids.contains(&self.sequences[index].request_id) {
                continue;
            }
            let sequence = &mut self.sequences[index];
            if sequence.is_finished() {
                continue;
            }
            finished_requests.push(FinishedRequestStats {
                finish_reason: reason,
                num_prompt_tokens: sequence.num_prompt_tokens(),
                num_cached_tokens: sequence.num_cached_tokens,
                num_generation_tokens: sequence.output_len(),
                timings: request_timings(sequence, finish),
            });
            sequence.status = SequenceStatus::Finished(reason);
            self.scheduler.remove(index);
            self.release_if_idle(index);
        }
        if !finished_requests.is_empty() {
            self.record_stats(IterationStats {
                finished_requests,
                ..IterationStats::default()
            });
        }
    }

    fn release_if_idle(&mut self, index: usize) {
        let sequence = &mut self.sequences[index];
        if sequence.in_flight > 0
            || !sequence.status.finished()
            || self.scheduler.held_for_load(sequence.request_id)
        {
            return;
        }
        if self.cache.held_for_save(sequence.request_id) {
            self.cache.keep_save_sources(sequence);
            return;
        }
        if self.admission.release(sequence.request_id) {
            self.cache.free_sequence(sequence);
            sequence.retire();
            self.free_slots.push(index);
        }
    }

    /// Submit one batch if there is work, including a final connector save.
    fn schedule_batch(&mut self) -> Result<bool> {
        let started = Instant::now();
        let output = self.scheduler.schedule(
            &mut self.sequences,
            &mut self.cache,
            self.in_flight.is_empty(),
            self.connector.as_mut(),
        )?;
        if self.config.cache.enable_prefix_caching {
            self.prefix_cache_stats.queries += output.prefix_cache_queries as u64;
            self.prefix_cache_stats.hits += output.prefix_cache_hits as u64;
        }
        if output.num_scheduled_tokens.is_empty() {
            if !self.in_flight.is_empty() {
                return Ok(false);
            }
            let transfers =
                self.connector.has_pending_saves() || self.scheduler.has_pending_loads();
            if !transfers || !self.connector.needs_worker() {
                if transfers || output.waiting_for_connector {
                    // Connectors are polled. Avoid spinning when the lookup is the only work.
                    std::thread::sleep(Duration::from_millis(1));
                    return Ok(false);
                }
                if self.scheduler.is_idle() {
                    return Ok(false);
                }
                return Err(Error::Engine(NO_REQUEST_FITS.into()));
            }
        }
        self.submit_batch(&output.num_scheduled_tokens, started)?;
        Ok(true)
    }

    fn submit_batch(&mut self, scheduled: &[(usize, usize)], started: Instant) -> Result<()> {
        let id = self.next_batch_id;
        self.next_batch_id += 1;
        let mut batch = Batch::prepare(&self.cache, &self.sequences, scheduled, &self.config, id)?;
        batch.add_zero_pages(self.cache.take_zero_pages());
        batch.set_connector_meta(self.connector.build_connector_meta());
        let entries = batch.entries().to_vec();
        // Inline submission runs the entire forward and sampler on this thread.
        let schedule = started.elapsed();
        self.execute.submit(batch)?;
        Scheduler::update_after_schedule(&mut self.sequences, &entries);
        self.in_flight.push_back((id, entries, schedule));
        Ok(())
    }

    pub fn step(&mut self) -> Result<EngineCoreOutputs> {
        if !self.schedule_batch()? {
            return Ok(EngineCoreOutputs::default());
        }
        let output = self.execute.take()?;
        self.update_from_output(output)
    }

    /// Inline execution has one result slot. Only the threaded executor can run ahead.
    pub fn step_with_batch_queue(&mut self) -> Result<EngineCoreOutputs> {
        if matches!(self.execute, Execute::Inline { .. }) {
            return self.step();
        }
        self.process_input_queue(!self.has_requests());
        while self.in_flight.len() < MAX_CONCURRENT_BATCHES {
            if !self.schedule_batch()? {
                break;
            }
        }
        if self.in_flight.is_empty() {
            return Ok(EngineCoreOutputs::default());
        }
        let output = self.execute.take()?;
        // Observe aborts that arrived during the forward before committing any sample.
        self.process_input_queue(false);
        self.update_from_output(output)
    }

    fn send_output(
        outputs: &Sender<Result<EngineCoreOutputs>>,
        step: Result<EngineCoreOutputs>,
    ) -> Result<Vec<u64>> {
        outputs
            .send(step)
            .map_err(|_| Error::Engine("the engine core's output queue closed".into()))?;
        Ok(Vec::new())
    }

    pub fn run_busy_loop(&mut self, outputs: &Sender<Result<EngineCoreOutputs>>) -> Result<()> {
        self.run_with_output(|step| Self::send_output(outputs, Ok(step)))
    }

    fn run_with_output(
        &mut self,
        mut handle: impl FnMut(EngineCoreOutputs) -> Result<Vec<u64>>,
    ) -> Result<()> {
        if matches!(self.execute, Execute::Inline { .. }) {
            self.input_closed = true;
        }
        while !self.input_closed || self.has_requests() {
            let produced = self.step_with_batch_queue()?;
            if !produced.outputs.is_empty() {
                // The ids a front-end handler returns are its stop-string finishes.
                let finished = handle(produced)?;
                if !finished.is_empty() {
                    self.end_requests(&finished, FinishReason::Stop);
                }
            }
        }
        Ok(())
    }

    fn book(
        &mut self,
        entries: Vec<BatchEntry>,
        output: ExecutorOutput,
        schedule: Duration,
    ) -> Result<EngineCoreOutputs> {
        if self.config.log_level >= log::LevelFilter::Debug {
            debug!(
                "{}",
                step_line(
                    entries.len() - output.dropped.len(),
                    entries
                        .iter()
                        .filter(|e| !output.dropped.contains(&e.index))
                        .map(|e| e.count)
                        .sum::<usize>(),
                    output.stored.len(),
                    schedule,
                    output.forward,
                    output.sample,
                    &output.kernels,
                )
            );
        }
        let drained = Scheduler::update_from_output(
            &mut self.sequences,
            &entries,
            &output.dropped,
            &mut self.cache,
        );
        for load in self.connector.get_finished() {
            let index = self.scheduler.finish_load(
                load.request_id,
                load.success,
                &mut self.sequences,
                &mut self.cache,
            )?;
            self.release_if_idle(index);
        }
        for request_id in self.connector.saves_done(&output.stored) {
            if let Some(index) = self.cache.release_save(request_id) {
                self.release_if_idle(index);
            }
        }
        let now = Instant::now();
        let mut prompt_tokens = 0;
        let mut cached_tokens = 0;
        let mut generated_tokens = 0;
        let mut time_to_first_tokens = Vec::new();
        let mut finished_requests = Vec::new();
        let mut outputs = EngineCoreOutputs::default();
        for sample in output.samples {
            let sequence = &mut self.sequences[sample.index];
            if sequence.is_finished() || sequence.request_id != sample.request_id {
                continue;
            }
            sequence.rng = sample.rng;
            let token = sample.token;
            let stop_token = sample.stop_token;
            let mut first_token = false;
            if !sample.eos {
                sequence.push(token);
                first_token = sequence.first_token.is_none();
                if first_token {
                    sequence.first_token = Some(now);
                }
                sequence.last_token = Some(now);
                generated_tokens += 1;
            }
            let reason = sample.finish_reason;
            let is_prefilling = !sequence.prefill_reported;
            if is_prefilling {
                prompt_tokens += sequence.num_prompt_tokens() - sequence.num_cached_tokens;
                cached_tokens += sequence.num_cached_tokens;
            }
            sequence.prefill_reported = true;
            let timings = request_timings(sequence, now);
            let num_cached_tokens = if is_prefilling {
                sequence.num_cached_tokens
            } else {
                0
            };
            outputs.outputs.push(EngineCoreOutput {
                request_id: sequence.request_id,
                new_token_ids: if sample.eos { Vec::new() } else { vec![token] },
                finish_reason: reason,
                stop_reason: stop_token.map(StopReason::TokenId),
                num_cached_tokens,
                timings,
            });
            if first_token {
                time_to_first_tokens.push(now.duration_since(sequence.arrival));
            }
            if let Some(finish_reason) = reason {
                finished_requests.push(FinishedRequestStats {
                    finish_reason,
                    num_prompt_tokens: sequence.num_prompt_tokens(),
                    num_cached_tokens: sequence.num_cached_tokens,
                    num_generation_tokens: sequence.output_len(),
                    timings,
                });
                sequence.status = SequenceStatus::Finished(finish_reason);
                self.scheduler.remove(sample.index);
                self.offer_to_store(sample.index);
                self.release_if_idle(sample.index);
            }
        }
        for index in drained {
            self.release_if_idle(index);
        }
        self.record_stats(IterationStats {
            num_prompt_tokens: prompt_tokens as u64,
            num_cached_tokens: cached_tokens as u64,
            num_generation_tokens: generated_tokens as u64,
            time_to_first_tokens,
            finished_requests,
        });
        Ok(outputs)
    }

    /// Hands one step's stats to every stat logger, with the scheduler's current state.
    fn record_stats(&mut self, iteration: IterationStats) {
        let scheduler = SchedulerStats {
            num_running_reqs: self.scheduler.num_running(),
            num_waiting_reqs: self.scheduler.num_waiting(&self.sequences),
            kv_cache_usage: self.cache.usage(),
            prefix_cache_stats: std::mem::take(&mut self.prefix_cache_stats),
        };
        for logger in &mut self.loggers {
            logger.record(&scheduler, &iteration);
            logger.log();
        }
    }

    /// A connector that accepts the blocks defers their release until `saves_done`.
    fn offer_to_store(&mut self, index: usize) {
        if self.config.kv_connector.is_none() {
            return;
        }
        let sequence = &self.sequences[index];
        let blocks = self.cache.reserve_save(index, sequence);
        if !self
            .connector
            .request_finished(sequence.request_id, &blocks)
        {
            self.cache.release_save(sequence.request_id);
        }
    }

    fn update_from_output(&mut self, output: ExecutorOutput) -> Result<EngineCoreOutputs> {
        let Some((id, entries, schedule)) = self.in_flight.pop_front() else {
            return Err(Error::Engine(
                "a batch came back that was not submitted".into(),
            ));
        };
        if output.id != id
            || entries
                .iter()
                .any(|entry| self.sequences[entry.index].request_id != entry.request_id)
        {
            return Err(Error::Engine("unexpected executor completion".into()));
        }
        self.book(entries, output, schedule)
    }

    fn process_input_queue(&mut self, mut block: bool) {
        while !self.input_closed {
            let message = if block {
                self.input.recv().map_err(|_| TryRecvError::Disconnected)
            } else {
                self.input.try_recv()
            };
            block = false;
            match message {
                Ok(EngineCoreMessage::Add(request)) => self.enqueue(request),
                Ok(EngineCoreMessage::Abort(ids)) => self.abort_requests(&ids),
                Err(TryRecvError::Disconnected) => self.input_closed = true,
                Err(TryRecvError::Empty) => break,
            }
        }
    }
}

/// The engine's stat loggers, as vLLM v1's `StatLoggerManager` builds them: the
/// Prometheus metrics always, the periodic summary line only at debug level. Each is
/// told, once, that the engine started.
fn stat_loggers(
    metrics: &Arc<Metrics>,
    model_name: String,
    config: &EngineConfig,
) -> Vec<Box<dyn StatLogger>> {
    let mut loggers: Vec<Box<dyn StatLogger>> = vec![Box::new(SharedMetrics(metrics.clone()))];
    if config.log_level >= log::LevelFilter::Debug {
        loggers.push(Box::new(LoggingStatLogger::new(
            model_name,
            config.scheduler.max_model_len,
            config.cache.block_size,
            config.cache.num_blocks,
            config.cache.enable_prefix_caching,
        )));
    }
    for logger in &mut loggers {
        logger.log_engine_initialized();
    }
    loggers
}

/// Hands each step's stats to the shared `Metrics`, so the client and the front end see
/// what the core recorded.
struct SharedMetrics(Arc<Metrics>);

impl StatLogger for SharedMetrics {
    fn record(&mut self, scheduler: &SchedulerStats, iteration: &IterationStats) {
        self.0.record_stats(scheduler, iteration);
    }
}

/// A request's timings so far: since it arrived, and per phase where the request reached
/// that phase's start, as `RequestTimings` carries them.
fn request_timings(sequence: &Sequence, now: Instant) -> RequestTimings {
    let between = |start: Instant, end: Instant| end.duration_since(start);
    let prefill_time = sequence
        .first_token
        .zip(sequence.first_scheduled)
        .map(|(token, scheduled)| between(scheduled, token));
    let decode_time = sequence
        .first_token
        .zip(sequence.last_token)
        .map(|(first, last)| between(first, last));
    RequestTimings {
        e2e: between(sequence.arrival, now),
        time_to_first_token: sequence
            .first_token
            .map(|token| between(sequence.arrival, token)),
        queue_time: sequence
            .first_scheduled
            .map(|scheduled| between(sequence.queued, scheduled)),
        prefill_time,
        time_per_output_token: match (decode_time, sequence.output_len()) {
            (Some(decode), generated) if generated > 1 => Some(decode / (generated as u32 - 1)),
            _ => None,
        },
        decode_time,
    }
}

/// The per-step debug line: what ran and how long each part of the step took, the kernels that
/// took time named after the forward's own duration.
fn step_line(
    sequences: usize,
    tokens: usize,
    saves: usize,
    schedule: Duration,
    forward: Duration,
    sample: Duration,
    kernels: &KernelTimes,
) -> String {
    let mut line = format!(
        "step: {sequences} sequences, {tokens} tokens, {saves} saves, \
         schedule {:.1} ms, forward {:.1} ms, sample {:.1} ms",
        schedule.as_secs_f64() * 1e3,
        forward.as_secs_f64() * 1e3,
        sample.as_secs_f64() * 1e3
    );
    let families = [
        ("matmul", kernels.matmul),
        ("kv_store", kernels.kv_store),
        ("attention", kernels.attention),
        ("delta_net", kernels.delta_net),
        ("norm", kernels.norm),
        ("rotary_embedding", kernels.rotary_embedding),
        ("embedding", kernels.embedding),
        ("dequantize", kernels.dequantize),
    ];
    let spent: Vec<String> = families
        .iter()
        .filter(|(_, time)| !time.is_zero())
        .map(|(name, time)| format!("{name} {:.1} ms", time.as_secs_f64() * 1e3))
        .collect();
    if !spent.is_empty() {
        line.push_str(" kernels ");
        line.push_str(&spent.join(" "));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_step_line_names_its_work_and_its_durations() {
        let line = step_line(
            3,
            42,
            0,
            Duration::from_micros(100),
            Duration::from_millis(12),
            Duration::from_micros(400),
            &KernelTimes::default(),
        );
        assert_eq!(
            line,
            "step: 3 sequences, 42 tokens, 0 saves, \
             schedule 0.1 ms, forward 12.0 ms, sample 0.4 ms"
        );
    }

    #[test]
    fn the_step_line_names_only_the_kernels_that_took_time() {
        let kernels = KernelTimes {
            matmul: Duration::from_micros(12_300),
            attention: Duration::from_micros(400),
            norm: Duration::from_micros(200),
            ..KernelTimes::default()
        };
        let line = step_line(
            1,
            8,
            0,
            Duration::from_micros(100),
            Duration::from_millis(12),
            Duration::from_micros(400),
            &kernels,
        );
        assert_eq!(
            line,
            "step: 1 sequences, 8 tokens, 0 saves, \
             schedule 0.1 ms, forward 12.0 ms, sample 0.4 ms \
             kernels matmul 12.3 ms attention 0.4 ms norm 0.2 ms"
        );
    }
}
