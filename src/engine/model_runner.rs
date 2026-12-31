use crate::config::EngineConfig;
use crate::engine::FinishReason;
use crate::engine::KVBytes;
use crate::engine::KVCacheManager;
use crate::engine::StatePage;
use crate::kernels::ThreadPool;
use crate::kernels::timing::KernelTimes;
use std::time::Duration;
use std::time::Instant;

use crate::engine::context::ForwardContext;
use crate::engine::kv_connector::ConnectorMeta;
use crate::engine::kv_connector::WorkerConnector;
use crate::engine::scheduler::BatchEntry;
use crate::engine::sequence::Sequence;
use crate::error::Error;
use crate::error::Result;
use crate::layers::sampler::sample_with_temperature;
use crate::models::Model;
use crate::models::ModelInfo;
use crate::sampling::Rng;
use crate::sampling::SamplingMetadata;

/// The token a step reads before the step before it has sampled it, as vLLM v1's placeholder
/// token: the model runner fills it from that step's sample.
pub const PLACEHOLDER: u32 = u32::MAX;

struct SampleRule {
    params: SamplingMetadata,
    rng: Rng,
    last: bool,
}

/// One model call: the tokens of several sequences grouped by sequence, the blocks they read
/// and write, and how each row of logits is sampled.
pub struct Batch {
    id: u64,
    entries: Vec<BatchEntry>,
    zero: Vec<StatePage>,
    tokens: Vec<u32>,
    positions: Vec<u32>,
    queries: Vec<u32>,
    seq_lens: Vec<u32>,
    block_tables: Vec<u32>,
    table_len: usize,
    state_groups: usize,
    state_page: usize,
    state_blocks: Vec<u32>,
    /// One per entry that samples, in that order.
    rules: Vec<SampleRule>,
    connector_meta: ConnectorMeta,
}

impl Batch {
    /// Prepares the step that `scheduled` describes. Every sequence gets the cache blocks its
    /// tokens need and the state pages of its step, which follow from how many steps it has run,
    /// and each sequence whose tokens are then all read gets a row of logits.
    pub fn prepare(
        cache: &KVCacheManager,
        sequences: &[Sequence],
        scheduled: &[(usize, usize)],
        config: &EngineConfig,
        id: u64,
    ) -> Result<Self> {
        let max_model_len = config.scheduler.max_model_len as usize;
        let state_groups = cache.num_state_groups();
        let mut total = 0;
        for (i, &(index, count)) in scheduled.iter().enumerate() {
            let sequence = sequences
                .get(index)
                .ok_or_else(|| Error::Engine("unknown sequence".into()))?;
            let start = sequence.num_computed_tokens + sequence.tokens_ahead;
            if count == 0
                || count > config.scheduler.max_num_batched_tokens - total
                || scheduled[..i].iter().any(|&(other, _)| index == other)
                || start > sequence.tokens()
                || start + count > sequence.tokens() + sequence.sampling_in_flight
                || start + count > max_model_len
            {
                return Err(Error::Engine("invalid scheduled tokens".into()));
            }
            if sequence.state.len() != state_groups
                || sequence
                    .state
                    .iter()
                    .any(|s| s.pair(sequence.steps).is_none())
                || sequence.blocks.len() < (start + count).div_ceil(cache.block_size())
            {
                return Err(Error::Engine("missing step reservation".into()));
            }
            total += count;
        }
        let mut batch = Self {
            id,
            entries: Vec::with_capacity(scheduled.len()),
            zero: Vec::new(),
            tokens: Vec::with_capacity(total),
            positions: Vec::with_capacity(total),
            queries: Vec::with_capacity(scheduled.len() + 1),
            seq_lens: Vec::with_capacity(scheduled.len()),
            block_tables: Vec::new(),
            table_len: 1,
            state_groups,
            state_page: cache.blocks_per_page(),
            state_blocks: Vec::new(),
            rules: Vec::new(),
            connector_meta: ConnectorMeta::default(),
        };
        for &(index, count) in scheduled {
            let sequence = &sequences[index];
            let known = sequence.tokens();
            let start = sequence.num_computed_tokens + sequence.tokens_ahead;
            let step = sequence.steps;
            let entry = BatchEntry::new(index, count, sequence);
            batch.queries.push(batch.tokens.len() as u32);
            for position in start..start + count {
                batch.tokens.push(if position < known {
                    sequence.token(position)
                } else {
                    PLACEHOLDER
                });
                batch.positions.push(position as u32);
            }
            batch.seq_lens.push((start + count) as u32);
            for state in &sequence.state {
                let (read, write) = state
                    .pair(step)
                    .expect("a scheduled sequence holds state pages");
                batch.state_blocks.extend_from_slice(read);
                batch.state_blocks.extend_from_slice(write);
            }
            batch.table_len = batch
                .table_len
                .max((start + count).div_ceil(cache.block_size()));
            batch.entries.push(entry);
        }
        batch.queries.push(batch.tokens.len() as u32);
        batch
            .block_tables
            .resize(scheduled.len() * batch.table_len, 0);
        for (b, entry) in batch.entries.iter().enumerate() {
            let sequence = &sequences[entry.index];
            let row = &mut batch.block_tables[b * batch.table_len..][..batch.table_len];
            let visible = (batch.seq_lens[b] as usize).div_ceil(cache.block_size());
            row[..visible].copy_from_slice(&sequence.blocks[..visible]);
            if entry.samples() {
                let produced = sequence.output_len() + sequence.sampling_in_flight + 1;
                batch.rules.push(SampleRule {
                    params: sequence.params.clone(),
                    rng: sequence.rng,
                    last: produced >= sequence.params.max_tokens as usize
                        || sequence.num_prompt_tokens() + produced >= max_model_len,
                });
            }
        }
        Ok(batch)
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn entries(&self) -> &[BatchEntry] {
        &self.entries
    }

    pub fn add_zero_pages(&mut self, pages: Vec<StatePage>) {
        self.zero.extend(pages);
    }

    pub fn set_connector_meta(&mut self, meta: ConnectorMeta) {
        self.connector_meta = meta;
    }
}

/// What the model runner sampled for one sequence in one batch: the token, whether it ends the
/// sequence, and the generator's state after the draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    pub index: usize,
    pub request_id: u64,
    pub token: u32,
    /// The token is the end-of-text token, which ends the request and is not kept.
    pub eos: bool,
    pub finish_reason: Option<FinishReason>,
    /// The token is one of the request's stop token ids, which ends the request.
    pub stop_token: Option<u32>,
    pub rng: Rng,
}

/// What one batch produced: a sample for each row, in the order of the entries that sample,
/// and the sequences whose step the runner dropped because the step before had ended them.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ExecutorOutput {
    pub id: u64,
    pub samples: Vec<Sample>,
    pub dropped: Vec<usize>,
    /// Finished requests whose save sources the connector no longer needs.
    pub stored: Vec<u64>,
    /// How long the model's forward and the sampling each took.
    pub forward: Duration,
    pub sample: Duration,
    /// How long each kernel family took inside the forward.
    pub kernels: KernelTimes,
}

/// One copy of the model and the cache bytes it runs on, as vLLM v1's model runner on the
/// worker; `execute` runs one batch.
pub struct ModelRunner {
    model: Box<dyn Model>,
    info: ModelInfo,
    config: EngineConfig,
    bytes: KVBytes,
    logits: Vec<f32>,
    step: Step,
    // At depth two a placeholder can only depend on the immediately preceding batch.
    previous: Vec<Sample>,
    pool: ThreadPool,
    worker: Option<Box<dyn WorkerConnector>>,
}

/// The step arrays as the model sees them: the kept entries of the last batch, compacted.
#[derive(Default)]
struct Step {
    tokens: Vec<u32>,
    positions: Vec<u32>,
    queries: Vec<u32>,
    seq_lens: Vec<u32>,
    block_tables: Vec<u32>,
    state_blocks: Vec<u32>,
    logits_indices: Vec<u32>,
    slot_mapping: Vec<usize>,
}

impl Step {
    fn clear(&mut self) {
        let Self {
            tokens,
            positions,
            queries,
            seq_lens,
            block_tables,
            state_blocks,
            logits_indices,
            slot_mapping,
        } = self;
        tokens.clear();
        positions.clear();
        queries.clear();
        seq_lens.clear();
        block_tables.clear();
        state_blocks.clear();
        logits_indices.clear();
        slot_mapping.clear();
    }
}

impl ModelRunner {
    pub fn new(
        model: Box<dyn Model>,
        config: EngineConfig,
        worker: Option<Box<dyn WorkerConnector>>,
    ) -> Result<(KVCacheManager, Self)> {
        let info = model.info();
        let scheduler = config.scheduler;
        if scheduler.max_num_seqs == 0
            || scheduler.max_num_batched_tokens < scheduler.max_num_seqs
            || scheduler.max_num_batched_tokens > u32::MAX as usize
            || !(2..=info.context_length).contains(&scheduler.max_model_len)
            || info.vocab_size == 0
            || config.num_threads == 0
        {
            return Err(Error::Config("invalid runner dimensions".into()));
        }
        let (cache, bytes) = KVCacheManager::new(
            &model.cache_specs(),
            &config.cache,
            config.kv_connector.is_some(),
        )?;
        // Direct callers can construct or edit EngineConfig after resolution.
        let blocks_per_state = cache
            .num_state_groups()
            .checked_mul(cache.blocks_per_page())
            .ok_or_else(|| Error::Config("invalid cache capacity".into()))?;
        config
            .cache
            .resolve_model_len(blocks_per_state, Some(scheduler.max_model_len))?;
        Ok((
            cache,
            Self {
                model,
                info,
                pool: ThreadPool::new(config.num_threads)?,
                config,
                bytes,
                logits: Vec::new(),
                step: Step::default(),
                previous: Vec::new(),
                worker,
            },
        ))
    }

    pub fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn bytes(&self) -> usize {
        self.bytes.bytes()
    }

    /// The logits the last batch computed, one row of the vocabulary for each entry that
    /// sampled, in that order.
    pub fn logits(&self, row: usize) -> &[f32] {
        let vocab = self.info.vocab_size as usize;
        &self.logits[row * vocab..][..vocab]
    }

    pub fn execute(&mut self, batch: &Batch) -> Result<ExecutorOutput> {
        self.bytes.zero_state_pages(&batch.zero);
        if let Some(worker) = &mut self.worker {
            worker.bind_connector_meta(batch.connector_meta.clone());
            worker.start_load_kv(&mut self.bytes)?;
        }
        let step = &mut self.step;
        step.clear();
        let mut output = ExecutorOutput {
            id: batch.id,
            samples: Vec::with_capacity(batch.rules.len()),
            dropped: Vec::new(),
            stored: Vec::new(),
            forward: Duration::ZERO,
            sample: Duration::ZERO,
            kernels: KernelTimes::default(),
        };
        let mut rules = batch.rules.iter();
        let mut rows = Vec::with_capacity(batch.rules.len());
        for (b, entry) in batch.entries.iter().enumerate() {
            let rule = entry
                .samples()
                .then(|| rules.next().expect("a rule per row"));
            let previous = if entry.known == 0 {
                let prev = self
                    .previous
                    .iter()
                    .find(|sample| {
                        sample.index == entry.index && sample.request_id == entry.request_id
                    })
                    .ok_or_else(|| Error::Engine("missing previous sample".into()))?;
                if prev.finish_reason.is_some() {
                    output.dropped.push(entry.index);
                    continue;
                }
                Some(prev)
            } else {
                None
            };
            let first = batch.queries[b] as usize;
            let last = batch.queries[b + 1] as usize;
            step.queries.push(step.tokens.len() as u32);
            let table = &batch.block_tables[b * batch.table_len..][..batch.table_len];
            let size = self.config.cache.block_size;
            for i in first..last {
                let pos = batch.positions[i] as usize;
                step.positions.push(batch.positions[i]);
                step.slot_mapping
                    .push(table[pos / size] as usize * size + pos % size);
                step.tokens
                    .push(previous.map_or(batch.tokens[i], |sample| sample.token));
            }
            step.seq_lens.push(batch.seq_lens[b]);
            let page = batch.state_page;
            let state = &batch.state_blocks[b * batch.state_groups * 2 * page..];
            step.state_blocks
                .extend_from_slice(&state[..batch.state_groups * 2 * page]);
            step.block_tables.extend_from_slice(table);
            if let Some(rule) = rule {
                step.logits_indices.push((step.tokens.len() - 1) as u32);
                rows.push((entry, rule, previous.map_or(rule.rng, |sample| sample.rng)));
            }
        }
        step.queries.push(step.tokens.len() as u32);
        self.previous.clear();
        if step.tokens.is_empty() {
            if let Some(worker) = &mut self.worker {
                output.stored = worker.wait_for_save(&self.bytes)?;
            }
            return Ok(output);
        }
        let vocab = self.info.vocab_size as usize;
        self.logits.clear();
        self.logits.resize(step.logits_indices.len() * vocab, 0.0);
        let forward_started = Instant::now();
        let kernels = self.pool.install(|| {
            self.model.forward(
                &ForwardContext {
                    tokens: &step.tokens,
                    positions: &step.positions,
                    queries: &step.queries,
                    slot_mapping: &step.slot_mapping,
                    seq_lens: &step.seq_lens,
                    block_tables: &step.block_tables,
                    state_groups: batch.state_groups,
                    state_page: batch.state_page,
                    state_blocks: &step.state_blocks,
                    logits_indices: &step.logits_indices,
                },
                &mut self.bytes.store(),
                &mut self.logits,
            );
            // The forward runs on a pool thread, so its kernel times are read where it ran.
            crate::kernels::timing::take()
        });
        output.forward = forward_started.elapsed();
        output.kernels = kernels;
        if let Some(worker) = &mut self.worker {
            worker.poll_loads(&mut self.bytes)?;
            output.stored = worker.wait_for_save(&self.bytes)?;
        }
        let sample_started = Instant::now();
        for (row, (entry, rule, mut rng)) in rows.into_iter().enumerate() {
            let token =
                sample_with_temperature(self.logits(row), rule.params.temperature, &mut rng)?;
            let eos = !rule.params.ignore_eos && token == self.info.eos_token_id;
            let stop_token = rule.params.stop_token_ids.contains(&token).then_some(token);
            let finish_reason = if eos || stop_token.is_some() {
                Some(FinishReason::Stop)
            } else if rule.last {
                Some(FinishReason::Length)
            } else {
                None
            };
            output.samples.push(Sample {
                index: entry.index,
                request_id: entry.request_id,
                token,
                eos,
                stop_token,
                finish_reason,
                rng,
            });
        }
        output.sample = sample_started.elapsed();
        self.previous.clone_from(&output.samples);
        Ok(output)
    }
}
