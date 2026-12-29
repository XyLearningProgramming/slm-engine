use std::sync::mpsc::{Receiver, Sender};
use std::thread::{JoinHandle, ThreadId};

use crate::config::EngineConfig;
use crate::error::{Error, Result};
use crate::models::Model;
use crate::sampling::{Rng, SamplingParams};

use super::model_runner::ModelRunner;
use super::scheduler::{Scheduler, SchedulerOutput};
use super::sequence::{FinishReason, Sequence, SequenceStatus, StopReason};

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

/// The engine core, as in vLLM v1: the scheduler, the model runner and the sampler, stepping
/// over every request. It runs on its own thread, where `run_busy_loop` takes requests from the
/// input queue, blocking on it when nothing is scheduled, and pushes each step's outputs onto
/// the output queue. `step` is the only loop body.
pub struct EngineCore {
    runner: ModelRunner,
    scheduler: Scheduler,
    eos_token_id: u32,
    sequences: Vec<Sequence>,
    /// Indices of finished sequences whose slot the next request takes.
    free_slots: Vec<usize>,
    rng: Rng,
    input: Receiver<EngineCoreMessage>,
}

impl EngineCore {
    /// Starts the engine core on its own thread and returns the handle on it, the queue of
    /// its outputs and the thread. The core keeps running until every handle on it is dropped
    /// and its last request finished.
    pub fn start(
        model: Box<dyn Model>,
        config: EngineConfig,
    ) -> Result<(
        EngineCoreClient,
        EngineCoreOutputQueue,
        JoinHandle<Result<()>>,
    )> {
        crate::kernels::set_count(config.num_threads);
        let eos_token_id = model.info().eos_token_id;
        let scheduler = Scheduler::new(config.scheduler);
        let (input, receiver) = std::sync::mpsc::channel();
        let (output, outputs) = std::sync::mpsc::channel();
        let mut core = EngineCore {
            runner: ModelRunner::new(model, config)?,
            scheduler,
            eos_token_id,
            sequences: Vec::new(),
            free_slots: Vec::new(),
            rng: Rng::new(0),
            input: receiver,
        };
        let thread = std::thread::Builder::new()
            .name("engine-core".into())
            .spawn(move || core.run_busy_loop(&output))?;
        let client = EngineCoreClient {
            input,
            thread: thread.thread().id(),
        };
        Ok((client, outputs, thread))
    }

    /// The settings the core runs with.
    pub fn config(&self) -> &EngineConfig {
        self.runner.config()
    }

    /// Whether any request is waiting or running.
    pub fn has_requests(&self) -> bool {
        !self.scheduler.is_idle()
    }

    /// Takes requests and aborts off the input queue. When `block` is set, waits for one
    /// message when none has arrived yet. Returns whether the queue is still open.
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

    /// Places a request for the next step.
    pub fn add_request(&mut self, request: EngineCoreRequest) -> Result<()> {
        let max_model_len = self.runner.config().scheduler.max_model_len as usize;
        if request.prompt_token_ids.is_empty() {
            return Err(Error::Tokenizer("the prompt encodes to no tokens".into()));
        }
        if request.prompt_token_ids.len() >= max_model_len {
            return Err(Error::Config(format!(
                "the prompt has {} tokens; max_model_len is {max_model_len} and room for at least one generated token is needed",
                request.prompt_token_ids.len()
            )));
        }
        let mut sequence =
            Sequence::new(request.request_id, request.prompt_token_ids, request.params);
        sequence.set_block_size(self.runner.cache().block_size());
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

    /// Takes requests out of the scheduler and the caches.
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
            self.runner.free(sequence);
            self.scheduler.remove(index);
            self.free_slots.push(index);
        }
    }

    /// Runs one step: schedules every request, runs the model over the scheduled tokens,
    /// samples one token for each request that read its last token, and appends the tokens.
    pub fn step(&mut self) -> Result<EngineCoreOutputs> {
        let SchedulerOutput {
            num_scheduled_tokens,
            ..
        } = self
            .scheduler
            .schedule(&mut self.sequences, self.runner.cache())?;
        let mut outputs = EngineCoreOutputs::default();
        if num_scheduled_tokens.is_empty() {
            if self.scheduler.is_idle() {
                return Ok(outputs);
            }
            return Err(Error::Cache(
                "no request can be scheduled: one needs more cache blocks than the pool holds"
                    .into(),
            ));
        }
        let sampled = self
            .runner
            .forward(&mut self.sequences, &num_scheduled_tokens)?;
        let max_model_len = self.runner.config().scheduler.max_model_len as usize;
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
            // A stop token id ends the request unless it only repeats the prompt's last token.
            let stop_token = (!stopped
                && sequence.params.stop_token_ids.contains(&token)
                && !(sequence.output_token_ids().len() == 1
                    && sequence.prompt_token_ids().last() == Some(&token)))
            .then_some(StopReason::TokenId(token));
            let reason = if stopped || stop_token.is_some() {
                Some(FinishReason::Stop)
            } else if sequence.output_token_ids().len() >= sequence.params.max_tokens as usize
                || sequence.tokens() >= max_model_len
            {
                Some(FinishReason::Length)
            } else {
                None
            };
            let first_token = sequence.output_token_ids().len() == 1;
            outputs.outputs.push(EngineCoreOutput {
                request_id: sequence.request_id,
                new_token_ids: if stopped { Vec::new() } else { vec![token] },
                finish_reason: reason,
                stop_reason: stop_token,
                num_cached_tokens: if first_token {
                    sequence.num_cached_tokens
                } else {
                    0
                },
            });
            if let Some(finish_reason) = reason {
                sequence.status = SequenceStatus::Finished(finish_reason);
                self.runner.free(sequence);
                self.scheduler.remove(index);
                self.free_slots.push(index);
            }
        }
        Ok(outputs)
    }

    /// One turn of the loop, as vLLM v1's `step_with_batch_queue`: takes everything that has
    /// arrived on the input queue, waiting for the first message when nothing is scheduled,
    /// then runs a step and returns what it produced.
    pub fn step_with_batch_queue(&mut self) -> Result<EngineCoreOutputs> {
        let open = self.process_input_queue(!self.has_requests())?;
        if !open && !self.has_requests() {
            return Ok(EngineCoreOutputs::default());
        }
        self.step()
    }

    /// Repeats `step_with_batch_queue` until the input queue closes and the last request
    /// finished, pushing each step's outputs onto `outputs`. When no request is scheduled, the
    /// core waits on its input queue instead of stepping; while requests run, it steps back to
    /// back, and a request that arrives meanwhile is picked up at the next step.
    pub fn run_busy_loop(&mut self, outputs: &Sender<Result<EngineCoreOutputs>>) -> Result<()> {
        loop {
            let produced = self.step_with_batch_queue()?;
            if produced.outputs.is_empty() && !self.has_requests() {
                return Ok(());
            }
            outputs
                .send(Ok(produced))
                .map_err(|_| Error::Cache("the engine core's output queue closed".into()))?;
        }
    }
}
