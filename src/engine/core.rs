use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::Sender;
use std::thread::JoinHandle;
use std::thread::ThreadId;

use crate::config::EngineConfig;
use crate::error::Error;
use crate::error::Result;
use crate::kernels::set_count;
use crate::models::Model;
use crate::sampling::Rng;
use crate::sampling::SamplingParams;

use super::KVCacheManager;
use super::StatePage;
use super::kv_connector::BlockKind;
use super::kv_connector::BlockRef;
use super::kv_connector::SchedulerConnector;
use super::kv_connector::build;
use super::model_runner::Batch;
use super::model_runner::BatchEntry;
use super::model_runner::ExecutorOutput;
use super::model_runner::ModelRunner;
use super::scheduler::Scheduler;
use super::scheduler::SchedulerOutput;
use super::sequence::FinishReason;
use super::sequence::Sequence;
use super::sequence::SequenceStatus;
use super::sequence::StopReason;

/// Steps that may be prepared at once: one running on the model and one waiting for it, as
/// vLLM v1's `max_concurrent_batches` defaults to two.
const MAX_CONCURRENT_BATCHES: usize = 2;

/// Why a step fails when no request fits the cache pool, even when it runs alone.
const NO_REQUEST_FITS: &str =
    "no request can be scheduled: one needs more cache blocks than the pool holds";

/// A request as the engine core takes it: its tokens, not its text.
pub struct EngineCoreRequest {
    pub request_id: u64,
    pub prompt_token_ids: Vec<u32>,
    pub params: SamplingParams,
}

/// What goes onto the engine core's input queue.
pub enum EngineCoreMessage {
    Add(EngineCoreRequest),
    Abort(Vec<u64>),
}

/// What one step produced for one request: the tokens it sampled in that step and, when the
/// request stopped, why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineCoreOutput {
    pub request_id: u64,
    pub new_token_ids: Vec<u32>,
    pub finish_reason: Option<FinishReason>,
    /// The stop string or stop token id that ended the request, when one did.
    pub stop_reason: Option<StopReason>,
    /// Prompt tokens a prefix cache hit spared the request; reported once its prompt is read.
    pub num_cached_tokens: usize,
}

impl EngineCoreOutput {
    /// Whether the request stopped in this output.
    pub fn finished(&self) -> bool {
        self.finish_reason.is_some()
    }
}

/// What one step produced, for every request that sampled a token in it.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct EngineCoreOutputs {
    pub outputs: Vec<EngineCoreOutput>,
}

/// The handle on the engine core from other threads, as vLLM's `EngineCoreClient`: requests
/// and aborts go onto the core's input queue, and whatever it produces comes back on the
/// output queue the core was started with.
#[derive(Clone)]
pub struct EngineCoreClient {
    input: Sender<EngineCoreMessage>,
    thread: ThreadId,
}

impl EngineCoreClient {
    /// Queues a request for the core.
    pub fn add_request(&self, request: EngineCoreRequest) {
        let _ = self.input.send(EngineCoreMessage::Add(request));
    }

    /// Queues the removal of requests, as when a client gives up on them.
    pub fn abort_requests(&self, request_ids: &[u64]) {
        if !request_ids.is_empty() {
            let _ = self
                .input
                .send(EngineCoreMessage::Abort(request_ids.to_vec()));
        }
    }

    /// The id of the thread the core runs on.
    pub fn thread(&self) -> ThreadId {
        self.thread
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

/// The engine core, as in vLLM v1: the scheduler, the cache manager and the sampler, stepping
/// over every request, with the model run by the executor. Built in process, `step` runs each
/// batch on the calling thread as it is scheduled. Started on its own thread, the core hands
/// each batch to an executor thread and may prepare the next step while the model runs, with
/// a placeholder token where the step before has not sampled yet; `step_with_batch_queue` is
/// its loop body, and `run_busy_loop` repeats it, blocking on the input queue when nothing is
/// scheduled.
pub struct EngineCore {
    execute: Execute,
    cache: KVCacheManager,
    scheduler: Scheduler,
    config: EngineConfig,
    sequences: Vec<Sequence>,
    /// Indices of finished sequences whose slot the next request takes.
    free_slots: Vec<usize>,
    rng: Rng,
    input: Receiver<EngineCoreMessage>,
    next_batch_id: u64,
    /// The entries of each batch in flight, oldest first, matched by batch id.
    in_flight: VecDeque<(u64, Vec<BatchEntry>)>,
    /// Fresh state pages the scheduler handed out, zeroed by the next batch.
    pending_zero_pages: Vec<StatePage>,
    /// The scheduler's half of the KV connector, if one is set.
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
        set_count(config.num_threads);
        let scheduler = Scheduler::new(config.scheduler);
        let (scheduler_side, worker) = build(&config)?;
        let (_input, receiver) = std::sync::mpsc::channel();
        let (cache, runner) = ModelRunner::new(model, config.clone(), Some(worker))?;
        let mut connector = scheduler_side;
        connector.bind_cache_layout(cache.state_groups(), cache.block_size());
        let mut cache = cache;
        cache.set_keep_state(config.kv_connector.is_some());
        Ok(Self {
            execute: Execute::Inline {
                runner: Box::new(runner),
                pending: None,
            },
            cache,
            scheduler,
            config,
            sequences: Vec::new(),
            free_slots: Vec::new(),
            rng: Rng::new(0),
            input: receiver,
            next_batch_id: 0,
            in_flight: VecDeque::new(),
            pending_zero_pages: Vec::new(),
            connector,
        })
    }

    /// Starts the core on its own thread, with an executor thread that runs the model, and
    /// returns the handle on it, the queue of its outputs and its thread. The core keeps
    /// running until every handle on it is dropped and its last request finished.
    pub fn start(
        model: Box<dyn Model>,
        config: EngineConfig,
    ) -> Result<(
        EngineCoreClient,
        EngineCoreOutputQueue,
        JoinHandle<Result<()>>,
    )> {
        set_count(config.num_threads);
        let scheduler = Scheduler::new(config.scheduler);
        let (scheduler_side, worker) = build(&config)?;
        let (input, receiver) = std::sync::mpsc::channel();
        let (output, outputs) = std::sync::mpsc::channel();
        let (cache, runner) = ModelRunner::new(model, config.clone(), Some(worker))?;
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
        connector.bind_cache_layout(cache.state_groups(), cache.block_size());
        let mut cache = cache;
        cache.set_keep_state(config.kv_connector.is_some());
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
            sequences: Vec::new(),
            free_slots: Vec::new(),
            rng: Rng::new(0),
            input: receiver,
            next_batch_id: 0,
            in_flight: VecDeque::new(),
            pending_zero_pages: Vec::new(),
            connector,
        };
        let thread = std::thread::Builder::new()
            .name("slm-engine-core".into())
            .spawn(move || core.run_busy_loop(&output))?;
        let client = EngineCoreClient {
            input,
            thread: thread.thread().id(),
        };
        Ok((client, outputs, thread))
    }

    /// The settings the core runs with.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// The bytes of the cache pool the executor owns.
    pub fn cache_bytes(&self) -> usize {
        self.execute.bytes()
    }

    /// Whether any request is waiting or running.
    pub fn has_requests(&self) -> bool {
        !self.scheduler.is_idle()
    }

    fn next_rng(&mut self, request: &EngineCoreRequest) -> Rng {
        request
            .params
            .seed
            .map(Rng::new)
            .unwrap_or_else(|| Rng::new(self.rng.next_u64()))
    }

    /// Places a request for the next step.
    pub fn add_request(&mut self, request: EngineCoreRequest) -> Result<()> {
        let max_model_len = self.config.scheduler.max_model_len as usize;
        if request.prompt_token_ids.is_empty() {
            return Err(Error::Tokenizer("the prompt encodes to no tokens".into()));
        }
        if request.prompt_token_ids.len() >= max_model_len {
            return Err(Error::Config(format!(
                "the prompt has {} tokens; max_model_len is {max_model_len} and room for at least one generated token is needed",
                request.prompt_token_ids.len()
            )));
        }
        let rng = self.next_rng(&request);
        let mut sequence = Sequence::new(
            request.request_id,
            request.prompt_token_ids,
            request.params,
            rng,
        );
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
        Ok(())
    }

    /// Takes requests out of the scheduler; their blocks go back once no step in flight
    /// reads them.
    pub fn abort_requests(&mut self, request_ids: &[u64]) {
        for index in 0..self.sequences.len() {
            if !request_ids.contains(&self.sequences[index].request_id) {
                continue;
            }
            let sequence = &mut self.sequences[index];
            if sequence.is_finished() {
                continue;
            }
            sequence.status = SequenceStatus::Finished(FinishReason::Aborted);
            self.scheduler.remove(index);
            self.release_if_idle(index);
        }
    }

    /// Gives a finished sequence's blocks back when no step in flight reads them, and frees
    /// its slot.
    fn release_if_idle(&mut self, index: usize) {
        let sequence = &mut self.sequences[index];
        if sequence.in_flight > 0 || !sequence.status.finished() || sequence.held_for_save {
            return;
        }
        self.cache.free_sequence(sequence);
        self.free_slots.push(index);
    }

    /// Schedules the next step and keeps its fresh state pages for the next batch.
    fn schedule(&mut self, may_preempt: bool) -> Result<Vec<(usize, usize)>> {
        let SchedulerOutput {
            num_scheduled_tokens,
            fresh_pages,
            ..
        } = self.scheduler.schedule(
            &mut self.sequences,
            &mut self.cache,
            may_preempt,
            self.connector.as_mut(),
        )?;
        self.pending_zero_pages.extend(fresh_pages);
        Ok(num_scheduled_tokens)
    }

    /// Prepares one batch from a scheduled step and gives it to the executor.
    fn submit_batch(&mut self, scheduled: &[(usize, usize)]) -> Result<()> {
        let id = self.next_batch_id;
        self.next_batch_id += 1;
        let mut batch = Batch::prepare(
            &mut self.cache,
            &mut self.sequences,
            scheduled,
            &self.config,
            id,
        )?;
        batch.add_zero_pages(std::mem::take(&mut self.pending_zero_pages));
        batch.set_connector_meta(self.connector.build_connector_meta());
        let entries = batch.entries().to_vec();
        self.execute.submit(batch)?;
        self.in_flight.push_back((id, entries));
        Ok(())
    }

    /// Runs one step: schedules a batch, runs it and books what it produced.
    pub fn step(&mut self) -> Result<EngineCoreOutputs> {
        let scheduled = self.schedule(true)?;
        if scheduled.is_empty() {
            if self.scheduler.is_idle() {
                return Ok(EngineCoreOutputs::default());
            }
            // A request waits for blocks a connector is still storing: this step stores them.
            if self.connector.has_pending_saves() {
                self.submit_batch(&[])?;
                let output = self.execute.take()?;
                return self.book(Vec::new(), output);
            }
            return Err(Error::Engine(NO_REQUEST_FITS.into()));
        }
        self.submit_batch(&scheduled)?;
        let output = self.execute.take()?;
        self.update_from_output(output)
    }

    /// One turn of the core's loop, as vLLM v1's `step_with_batch_queue`: while there is room
    /// for another batch, the next step is scheduled and handed to the executor, so the model
    /// never waits for the scheduler; then the oldest batch's result is booked and returned.
    /// When nothing is waiting or running, the core waits on its input queue for a request
    /// instead of stepping an idle engine.
    pub fn step_with_batch_queue(&mut self) -> Result<EngineCoreOutputs> {
        loop {
            let idle = !self.has_requests() && self.in_flight.is_empty();
            let open = self.process_input_queue(idle)?;
            if !open && !self.has_requests() && self.in_flight.is_empty() {
                return Ok(EngineCoreOutputs::default());
            }
            while self.in_flight.len() < MAX_CONCURRENT_BATCHES {
                let scheduled = self.schedule(self.in_flight.is_empty())?;
                if scheduled.is_empty() {
                    break;
                }
                self.submit_batch(&scheduled)?;
            }
            if self.in_flight.is_empty() && self.connector.has_pending_saves() {
                self.submit_batch(&[])?;
            }
            let Some((id, entries)) = self.in_flight.pop_front() else {
                if !self.has_requests() {
                    continue;
                }
                return Err(Error::Engine(NO_REQUEST_FITS.into()));
            };
            let output = self.execute.take()?;
            debug_assert_eq!(output.id, id);
            return self.book(entries, output);
        }
    }

    /// Repeats `step_with_batch_queue` until the input queue closes and the last request
    /// finished, pushing each step's outputs onto `outputs`. When no request is scheduled,
    /// the core waits on its input queue; while requests run, it steps back to back, and a
    /// request that arrives meanwhile is picked up at the next step.
    pub fn run_busy_loop(&mut self, outputs: &Sender<Result<EngineCoreOutputs>>) -> Result<()> {
        loop {
            let produced = self.step_with_batch_queue()?;
            if produced.outputs.is_empty()
                && !self.has_requests()
                && self.in_flight.is_empty()
                && !self.connector.has_pending_saves()
            {
                return Ok(());
            }
            outputs
                .send(Ok(produced))
                .map_err(|_| Error::Engine("the engine core's output queue closed".into()))?;
        }
    }

    /// Books what one batch produced: its sequences' steps are computed, the tokens sampled
    /// are appended, a request that stopped is finished, and a finished sequence's blocks go
    /// back once no step in flight reads them.
    fn book(
        &mut self,
        entries: Vec<BatchEntry>,
        output: ExecutorOutput,
    ) -> Result<EngineCoreOutputs> {
        let released = self
            .cache
            .complete(&mut self.sequences, &entries, &output.dropped);
        for index in released {
            self.free_slots.push(index);
        }
        for request_id in self.connector.saves_done(&output.stored) {
            if let Some(index) = self
                .sequences
                .iter()
                .position(|sequence| sequence.request_id == request_id)
            {
                self.sequences[index].held_for_save = false;
                self.release_if_idle(index);
            }
        }
        let max_model_len = self.config.scheduler.max_model_len as usize;
        let mut outputs = EngineCoreOutputs::default();
        for sample in output.samples {
            let sequence = &mut self.sequences[sample.index];
            sequence.rng = sample.rng;
            let token = sample.token;
            let stop_token = sample.stop_token;
            if !sample.eos {
                sequence.push(token);
            }
            let reason = if sample.eos || stop_token.is_some() {
                Some(FinishReason::Stop)
            } else if sequence.output_len() >= sequence.params.max_tokens as usize
                || sequence.tokens() >= max_model_len
            {
                Some(FinishReason::Length)
            } else {
                None
            };
            let first_token = sequence.output_len() == 1;
            outputs.outputs.push(EngineCoreOutput {
                request_id: sequence.request_id,
                new_token_ids: if sample.eos { Vec::new() } else { vec![token] },
                finish_reason: reason,
                stop_reason: stop_token.map(StopReason::TokenId),
                num_cached_tokens: if first_token {
                    sequence.num_cached_tokens
                } else {
                    0
                },
            });
            if let Some(finish_reason) = reason {
                sequence.status = SequenceStatus::Finished(finish_reason);
                self.scheduler.remove(sample.index);
                let blocks = finished_blocks(sequence);
                sequence.held_for_save = self
                    .connector
                    .request_finished(sequence.request_id, &blocks);
                self.release_if_idle(sample.index);
            }
        }
        Ok(outputs)
    }

    fn update_from_output(&mut self, output: ExecutorOutput) -> Result<EngineCoreOutputs> {
        let Some((_, entries)) = self.in_flight.pop_front() else {
            return Err(Error::Engine(
                "a batch came back that was not submitted".into(),
            ));
        };
        self.book(entries, output)
    }

    fn process_input_queue(&mut self, block: bool) -> Result<bool> {
        if block {
            match self.input.recv() {
                Err(_) => return Ok(false),
                Ok(message) => self.handle(message)?,
            }
        }
        while let Ok(message) = self.input.try_recv() {
            self.handle(message)?;
        }
        Ok(true)
    }

    fn handle(&mut self, message: EngineCoreMessage) -> Result<()> {
        match message {
            EngineCoreMessage::Add(request) => self.add_request(request),
            EngineCoreMessage::Abort(ids) => {
                self.abort_requests(&ids);
                Ok(())
            }
        }
    }
}

/// The blocks of a finished request a connector may store: every key/value block that is
/// full, and the state page each recurrent group kept at the last block boundary.
fn finished_blocks(sequence: &Sequence) -> Vec<BlockRef> {
    let block_size = sequence.block_size;
    let full_blocks = sequence.num_computed_tokens / block_size;
    let mut blocks: Vec<BlockRef> = (0..full_blocks)
        .map(|i| BlockRef {
            block_id: sequence.blocks[i],
            hash: sequence.block_hashes[i],
            kind: BlockKind::KeyValue,
        })
        .collect();
    if let Some(boundary) = sequence.checkpoint {
        for (group, state) in sequence.state.iter().enumerate() {
            if let Some(page) = state.kept_page() {
                blocks.extend(page.iter().map(|&block_id| BlockRef {
                    block_id,
                    hash: boundary,
                    kind: BlockKind::State { group },
                }));
            }
        }
    }
    blocks
}
