use std::collections::HashSet;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::Sender;
use std::sync::mpsc::TryRecvError;
use std::thread::JoinHandle;
use std::thread::ThreadId;

use crate::config::EngineConfig;
use crate::error::Error;
use crate::error::Result;
use crate::logging::raise_level;
use crate::models::Model;
use crate::sampling::Rng;
use crate::sampling::SamplingParams;
use log::debug;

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

const NO_REQUEST_FITS: &str =
    "no request can be scheduled: one needs more cache blocks than the pool holds";

pub struct EngineCoreRequest {
    pub request_id: u64,
    pub prompt_token_ids: Vec<u32>,
    pub params: SamplingParams,
}

#[derive(Clone)]
struct Admission {
    live: Arc<Mutex<HashSet<u64>>>,
    vocab_size: u32,
    max_model_len: usize,
    max_prompt_tokens: usize,
}

impl Admission {
    fn new(runner: &ModelRunner, cache: &KVCacheManager) -> Self {
        let config = runner.config();
        let groups = cache.state_groups();
        let state_blocks = 2 * groups * cache.blocks_per_page_of(groups);
        let kv_blocks = config.cache.num_blocks.saturating_sub(state_blocks);
        Self {
            live: Arc::default(),
            vocab_size: runner.info().vocab_size,
            max_prompt_tokens: kv_blocks.saturating_mul(cache.block_size()),
            max_model_len: config.scheduler.max_model_len as usize,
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
        if prompt.len() > self.max_prompt_tokens {
            return Err(Error::Config(format!(
                "the prompt has {} tokens, but the cache can hold at most {}",
                prompt.len(),
                self.max_prompt_tokens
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
    sequences: Vec<Sequence>,
    /// Indices of finished sequences whose slot the next request takes.
    free_slots: Vec<usize>,
    rng: Rng,
    input: Receiver<EngineCoreMessage>,
    input_closed: bool,
    admission: Admission,
    next_batch_id: u64,
    /// The entries of each batch in flight, oldest first, matched by batch id.
    in_flight: VecDeque<(u64, Vec<BatchEntry>)>,
    /// Fresh state pages the scheduler handed out, zeroed by the next batch.
    pending_zero_pages: Vec<StatePage>,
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
        let (cache, runner) = ModelRunner::new(model, config.clone(), Some(worker))?;
        let admission = Admission::new(&runner, &cache);
        let mut connector = scheduler_side;
        connector.bind_cache_layout(
            cache.state_groups(),
            cache.blocks_per_page_of(cache.state_groups()),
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
            sequences: Vec::new(),
            free_slots: Vec::new(),
            rng: Rng::new(0),
            input: receiver,
            input_closed: false,
            admission,
            next_batch_id: 0,
            in_flight: VecDeque::new(),
            pending_zero_pages: Vec::new(),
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
        raise_level(config.log_level);
        let scheduler = Scheduler::new(config.scheduler);
        let (scheduler_side, worker) = build(&config)?;
        let (input, receiver) = std::sync::mpsc::channel();
        let (output, outputs) = std::sync::mpsc::channel();
        let (cache, runner) = ModelRunner::new(model, config.clone(), Some(worker))?;
        let admission = Admission::new(&runner, &cache);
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
            cache.state_groups(),
            cache.blocks_per_page_of(cache.state_groups()),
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
            sequences: Vec::new(),
            free_slots: Vec::new(),
            rng: Rng::new(0),
            input: receiver,
            input_closed: false,
            admission: admission.clone(),
            next_batch_id: 0,
            in_flight: VecDeque::new(),
            pending_zero_pages: Vec::new(),
            connector,
        };
        let thread = std::thread::Builder::new()
            .name("slm-engine-core".into())
            .spawn(move || {
                let result = core.run_busy_loop(&output);
                if let Err(e) = &result {
                    let _ = output.send(Err(Error::Engine(e.to_string())));
                }
                result
            })?;
        let client = EngineCoreClient {
            input,
            admission,
            thread: thread.thread().id(),
        };
        Ok((client, outputs, thread))
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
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
        self.enqueue(request);
        Ok(())
    }

    fn enqueue(&mut self, request: EngineCoreRequest) {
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
    }

    /// Requests taken out keep their blocks until no step in flight reads them.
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

    fn release_if_idle(&mut self, index: usize) {
        let sequence = &mut self.sequences[index];
        if sequence.in_flight > 0 || !sequence.status.finished() || sequence.held_for_save.is_some()
        {
            return;
        }
        if self.admission.release(sequence.request_id) {
            self.cache.free_sequence(sequence);
            self.free_slots.push(index);
        }
    }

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

    fn submit_batch(&mut self, scheduled: &[(usize, usize)]) -> Result<()> {
        let id = self.next_batch_id;
        self.next_batch_id += 1;
        let mut batch = Batch::prepare(
            &self.cache,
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

    pub fn step(&mut self) -> Result<EngineCoreOutputs> {
        let scheduled = self.schedule(true)?;
        if scheduled.is_empty() && !self.connector.has_pending_saves() {
            if self.scheduler.is_idle() {
                return Ok(EngineCoreOutputs::default());
            }
            return Err(Error::Engine(NO_REQUEST_FITS.into()));
        }
        self.submit_batch(&scheduled)?;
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
            let scheduled = self.schedule(self.in_flight.is_empty())?;
            if scheduled.is_empty() {
                break;
            }
            self.submit_batch(&scheduled)?;
        }
        if self.in_flight.is_empty() {
            if self.connector.has_pending_saves() {
                self.submit_batch(&[])?;
            } else if self.scheduler.is_idle() {
                return Ok(EngineCoreOutputs::default());
            } else {
                return Err(Error::Engine(NO_REQUEST_FITS.into()));
            }
        }
        let output = self.execute.take()?;
        // Observe aborts that arrived during the forward before committing any sample.
        self.process_input_queue(false);
        self.update_from_output(output)
    }

    pub fn run_busy_loop(&mut self, outputs: &Sender<Result<EngineCoreOutputs>>) -> Result<()> {
        if matches!(self.execute, Execute::Inline { .. }) {
            self.input_closed = true;
        }
        while !self.input_closed || self.has_requests() {
            let produced = self.step_with_batch_queue()?;
            if !produced.outputs.is_empty() {
                outputs
                    .send(Ok(produced))
                    .map_err(|_| Error::Engine("the engine core's output queue closed".into()))?;
            }
        }
        Ok(())
    }

    fn book(
        &mut self,
        entries: Vec<BatchEntry>,
        output: ExecutorOutput,
    ) -> Result<EngineCoreOutputs> {
        if self.config.log_level >= log::LevelFilter::Debug {
            debug!(
                "step: {} sequences, {} tokens, {} saves",
                entries.len() - output.dropped.len(),
                entries
                    .iter()
                    .filter(|e| !output.dropped.contains(&e.index))
                    .map(|e| e.count)
                    .sum::<usize>(),
                output.stored.len(),
            );
        }
        let drained = self
            .cache
            .complete(&mut self.sequences, &entries, &output.dropped);
        for request_id in self.connector.saves_done(&output.stored) {
            if let Some(index) = self
                .sequences
                .iter()
                .position(|s| s.request_id == request_id && s.held_for_save.is_some())
            {
                let held = self.sequences[index].held_for_save.take();
                for page in held.iter().flatten() {
                    self.cache.free(page);
                }
                self.release_if_idle(index);
            }
        }
        let mut outputs = EngineCoreOutputs::default();
        for sample in output.samples {
            let sequence = &mut self.sequences[sample.index];
            if sequence.is_finished() || sequence.request_id != sample.request_id {
                continue;
            }
            sequence.rng = sample.rng;
            let token = sample.token;
            let stop_token = sample.stop_token;
            if !sample.eos {
                sequence.push(token);
            }
            let reason = sample.finish_reason;
            let is_prefilling = !sequence.prefill_reported;
            sequence.prefill_reported = true;
            outputs.outputs.push(EngineCoreOutput {
                request_id: sequence.request_id,
                new_token_ids: if sample.eos { Vec::new() } else { vec![token] },
                finish_reason: reason,
                stop_reason: stop_token.map(StopReason::TokenId),
                num_cached_tokens: if is_prefilling {
                    sequence.num_cached_tokens
                } else {
                    0
                },
            });
            if let Some(finish_reason) = reason {
                sequence.status = SequenceStatus::Finished(finish_reason);
                self.scheduler.remove(sample.index);
                self.offer_to_store(sample.index);
                self.release_if_idle(sample.index);
            }
        }
        for index in drained {
            self.release_if_idle(index);
        }
        Ok(outputs)
    }

    /// Hands a finished sequence's blocks to the connector: every key/value block that is
    /// full, and the state it kept at its last block boundary. The cache holds that state even
    /// after a later step swapped the page out of the sequence. When the connector takes the
    /// blocks, they stay held until the store has them.
    fn offer_to_store(&mut self, index: usize) {
        if self.config.kv_connector.is_none() {
            return;
        }
        let sequence = &mut self.sequences[index];
        let boundary = sequence.checkpoint;
        let kept = boundary
            .and_then(|hash| self.cache.find_checkpoint(hash))
            .unwrap_or_default();
        let mut blocks = finished_blocks(sequence);
        if let Some(hash) = boundary {
            blocks.extend(kept.iter().enumerate().flat_map(|(group, page)| {
                page.iter()
                    .enumerate()
                    .map(move |(fragment, &block_id)| BlockRef {
                        block_id,
                        hash,
                        kind: BlockKind::State { group, fragment },
                    })
            }));
        }
        let taken = self
            .connector
            .request_finished(sequence.request_id, &blocks);
        if taken {
            sequence.held_for_save = Some(kept);
        } else {
            for page in &kept {
                self.cache.free(page);
            }
        }
    }

    fn update_from_output(&mut self, output: ExecutorOutput) -> Result<EngineCoreOutputs> {
        let Some((id, entries)) = self.in_flight.pop_front() else {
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
        self.book(entries, output)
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

/// The full key/value blocks of a finished request, which a connector may store.
fn finished_blocks(sequence: &Sequence) -> Vec<BlockRef> {
    let block_size = sequence.block_size;
    let full_blocks = sequence.num_computed_tokens / block_size;
    (0..full_blocks)
        .map(|i| BlockRef {
            block_id: sequence.blocks[i],
            hash: sequence.block_hashes[i],
            kind: BlockKind::KeyValue,
        })
        .collect()
}
