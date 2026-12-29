use crate::config::EngineConfig;
use crate::engine::KVBytes;
use crate::engine::KVCacheManager;
use crate::engine::StateBlocks;
use crate::engine::StatePage;

use crate::engine::context::ForwardContext;
use crate::engine::kv_connector::ConnectorMeta;
use crate::engine::kv_connector::WorkerConnector;
use crate::engine::sequence::Sequence;
use crate::error::Error;
use crate::error::Result;
use crate::layers::sampler::sample;
use crate::models::Model;
use crate::models::ModelInfo;
use crate::sampling::Rng;
use crate::sampling::SamplingParams;
use std::collections::HashMap;
use std::collections::HashSet;

/// The token a step reads before the step before it has sampled it, as vLLM v1's placeholder
/// token: the model runner fills it from that step's sample.
pub const PLACEHOLDER: u32 = u32::MAX;

/// One scheduled sequence in a batch: its index among the engine's sequences, how many tokens
/// the step reads, which step of the sequence it is, and how many tokens the sequence holds
/// when the batch is prepared. A position at or past that many reads the token the step
/// before samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchEntry {
    pub index: usize,
    /// The request's id, which the model runner knows a sequence by across batches.
    pub request_id: u64,
    pub count: usize,
    pub step: usize,
    known: usize,
}

impl BatchEntry {
    /// Whether the step reads through the sequence's last token and so samples one.
    pub fn samples(&self) -> bool {
        self.count >= self.known
    }
}

/// How one row of a batch is sampled: the sequence's parameters, its generator, the last token
/// of its prompt, which a stop token id must not merely repeat, and how many tokens the
/// sequence may hold.
struct SampleRule {
    params: SamplingParams,
    rng: Rng,
    prompt_last: Option<u32>,
    max_tokens: usize,
    max_model_len: usize,
    prompt_len: usize,
}

/// One model call, prepared by the engine core and run by the model runner: the tokens of
/// several sequences grouped by sequence, the blocks they read and write, and how each row of
/// logits is sampled.
pub struct Batch {
    id: u64,
    entries: Vec<BatchEntry>,
    /// Fresh state pages, which start at zero.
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
    /// The sampling rule of each row, in the order of the entries that sample.
    rules: Vec<SampleRule>,
    /// What the connector's halves do with this batch.
    connector_meta: ConnectorMeta,
}

impl Batch {
    /// Prepares the step that `scheduled` describes: for each sequence, its index and how many
    /// tokens it reads, which may be the one token the step before has not sampled yet. Every
    /// sequence gets the cache blocks its tokens need and the state pages of its step, which
    /// follow from how many steps it has run, and each sequence whose tokens are then all read
    /// gets a row of logits.
    pub fn prepare(
        cache: &mut KVCacheManager,
        sequences: &mut [Sequence],
        scheduled: &[(usize, usize)],
        config: &EngineConfig,
        id: u64,
    ) -> Result<Self> {
        let total: usize = scheduled.iter().map(|&(_, count)| count).sum();
        assert!(
            total <= config.scheduler.max_num_batched_tokens,
            "a step reads {total} tokens, more than the {} allowed",
            config.scheduler.max_num_batched_tokens
        );
        let max_model_len = config.scheduler.max_model_len as usize;
        let state_groups = cache.state_groups();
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
            state_page: cache.blocks_per_page_of(state_groups),
            state_blocks: Vec::new(),
            rules: Vec::new(),
            connector_meta: ConnectorMeta::default(),
        };
        for &(index, count) in scheduled {
            let sequence = &mut sequences[index];
            let known = sequence.tokens();
            let start = sequence.num_computed_tokens + sequence.tokens_ahead;
            let step = sequence.steps;
            assert!(
                start <= known && start + count <= known + 1,
                "a step reads {count} tokens from position {start} of a sequence of {known} tokens"
            );
            assert!(
                start + count <= max_model_len,
                "a step reads past max_model_len {max_model_len}"
            );
            if sequence.block_size == 0 {
                sequence.set_block_size(cache.block_size());
            }
            sequence.state.resize(state_groups, StateBlocks::default());
            let short =
                || Error::Engine("the pool ran short for a step the scheduler admitted".into());
            batch.zero.extend(
                cache
                    .allocate_states(&mut sequence.state)
                    .ok_or_else(short)?,
            );
            batch.zero.extend(
                cache
                    .ensure_writable(&mut sequence.state, step)
                    .ok_or_else(short)?,
            );
            if !cache.allocate_slots(&mut sequence.blocks, start, count) {
                return Err(short());
            }
            let entry = BatchEntry {
                index,
                request_id: sequence.request_id,
                count,
                step,
                known: known - start,
            };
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
            batch.table_len = batch.table_len.max(sequence.blocks.len());
            batch.entries.push(entry);
            sequence.in_flight += 1;
            sequence.tokens_ahead += count;
            sequence.sampling_in_flight += entry.samples() as usize;
            sequence.steps += 1;
        }
        batch.queries.push(batch.tokens.len() as u32);
        batch
            .block_tables
            .resize(scheduled.len() * batch.table_len, 0);
        for (b, entry) in batch.entries.iter().enumerate() {
            let sequence = &sequences[entry.index];
            let row = &mut batch.block_tables[b * batch.table_len..][..batch.table_len];
            row[..sequence.blocks.len()].copy_from_slice(&sequence.blocks);
            if entry.samples() {
                batch.rules.push(SampleRule {
                    params: sequence.params.clone(),
                    rng: sequence.rng,
                    prompt_last: sequence.prompt_token_ids().last().copied(),
                    max_tokens: sequence.params.max_tokens as usize,
                    max_model_len: config.scheduler.max_model_len as usize,
                    prompt_len: sequence.num_prompt_tokens(),
                });
            }
        }
        Ok(batch)
    }

    /// The batch's id.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The entries, each with the index of its sequence, how many tokens it reads and which
    /// step of the sequence it is.
    pub fn entries(&self) -> &[BatchEntry] {
        &self.entries
    }

    /// Adds state pages the executor zeroes before it runs the batch.
    pub fn add_zero_pages(&mut self, pages: Vec<StatePage>) {
        self.zero.extend(pages);
    }

    /// Sets what the connector's halves do with this batch.
    pub fn set_connector_meta(&mut self, meta: ConnectorMeta) {
        self.connector_meta = meta;
    }
}

/// What the model runner sampled for one sequence in one batch: the token, whether that token
/// ends the sequence, and the generator's state after the draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    pub index: usize,
    pub request_id: u64,
    pub token: u32,
    /// The token is the end-of-text token, which ends the request and is not kept.
    pub eos: bool,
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
    /// The finished requests whose blocks the connector stored in this batch.
    pub stored: Vec<u64>,
}

/// One copy of the model and the cache bytes it runs on, as vLLM v1's model runner on the
/// worker. `execute` runs one batch: it zeroes the fresh state pages, fills each placeholder
/// token from the sample of the step before it, drops the sequences that step already ended,
/// runs the model and samples a token for each row, remembering what each sequence sampled.
pub struct ModelRunner {
    model: Box<dyn Model>,
    info: ModelInfo,
    config: EngineConfig,
    bytes: KVBytes,
    logits: Vec<f32>,
    step: Step,
    /// The last token each request sampled and how many it has sampled, by request id, which
    /// stays the request's own when a sequence's slot is taken over by another request.
    samples: HashMap<u64, (u32, usize)>,
    /// The requests whose last sample ended them.
    finished: HashSet<u64>,
    /// The executor's half of the KV connector, if one is set.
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
        } = self;
        tokens.clear();
        positions.clear();
        queries.clear();
        seq_lens.clear();
        block_tables.clear();
        state_blocks.clear();
        logits_indices.clear();
    }
}

impl ModelRunner {
    /// Builds the runner over the model and the cache bytes, and the cache manager that the
    /// engine core keeps.
    pub fn new(
        model: Box<dyn Model>,
        config: EngineConfig,
        worker: Option<Box<dyn WorkerConnector>>,
    ) -> Result<(KVCacheManager, Self)> {
        let info = model.info();
        let (cache, bytes) = KVCacheManager::new(&model.cache_specs(), &config.cache)?;
        Ok((
            cache,
            Self {
                model,
                info,
                config,
                bytes,
                logits: Vec::new(),
                step: Step::default(),
                samples: HashMap::new(),
                finished: HashSet::new(),
                worker,
            },
        ))
    }

    pub fn info(&self) -> ModelInfo {
        self.info
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// The cache bytes the runner owns.
    pub fn bytes(&self) -> usize {
        self.bytes.bytes()
    }

    /// The logits the last batch computed, one row of the vocabulary for each entry that
    /// sampled, in that order.
    pub fn logits(&self, row: usize) -> &[f32] {
        let vocab = self.info.vocab_size as usize;
        &self.logits[row * vocab..][..vocab]
    }

    /// Runs one batch and samples its rows.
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
        };
        let mut rules = batch.rules.iter();
        let mut rows: Vec<(usize, u64, usize)> = Vec::with_capacity(batch.rules.len());
        let mut kept = 0;
        for (b, entry) in batch.entries.iter().enumerate() {
            if self.finished.contains(&entry.request_id) {
                output.dropped.push(entry.index);
                continue;
            }
            let first = batch.queries[b] as usize;
            let last = batch.queries[b + 1] as usize;
            let start = batch.positions[first] as usize;
            step.queries.push(step.tokens.len() as u32);
            for &position in &batch.positions[first..last] {
                step.positions.push(position);
                step.tokens
                    .push(if (position as usize) < start + entry.known {
                        batch.tokens[first + (position as usize - start)]
                    } else {
                        self.samples[&entry.request_id].0
                    });
            }
            step.seq_lens.push(batch.seq_lens[b]);
            let page = batch.state_page;
            let state = &batch.state_blocks[b * batch.state_groups * 2 * page..];
            step.state_blocks
                .extend_from_slice(&state[..batch.state_groups * 2 * page]);
            step.block_tables
                .extend_from_slice(&batch.block_tables[b * batch.table_len..][..batch.table_len]);
            if entry.samples() {
                step.logits_indices.push((step.tokens.len() - 1) as u32);
                rules.next().expect("a rule per row");
                rows.push((entry.index, entry.request_id, step.logits_indices.len() - 1));
            }
            kept += 1;
        }
        step.queries.push(step.tokens.len() as u32);
        if kept == 0 {
            if let Some(worker) = &mut self.worker {
                output.stored = worker.wait_for_save(&self.bytes)?;
            }
            return Ok(output);
        }
        let vocab = self.info.vocab_size as usize;
        self.logits.clear();
        self.logits.resize(step.logits_indices.len() * vocab, 0.0);
        self.model.forward(
            &ForwardContext {
                tokens: &step.tokens,
                positions: &step.positions,
                queries: &step.queries,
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
        if let Some(worker) = &mut self.worker {
            output.stored = worker.wait_for_save(&self.bytes)?;
        }
        for (row, rule) in rows.iter().zip(&batch.rules) {
            output.samples.push(self.sample(row.2, row.0, row.1, rule)?);
        }
        // A dropped entry was the request's last step, so the runner forgets the request.
        for entry in batch
            .entries
            .iter()
            .filter(|e| output.dropped.contains(&e.index))
        {
            self.samples.remove(&entry.request_id);
            self.finished.remove(&entry.request_id);
        }
        Ok(output)
    }

    fn sample(
        &mut self,
        row: usize,
        index: usize,
        request_id: u64,
        rule: &SampleRule,
    ) -> Result<Sample> {
        let vocab = self.info.vocab_size as usize;
        let row = &self.logits[row * vocab..][..vocab];
        let mut rng = rule.rng;
        let token = sample(row, &rule.params, &mut rng)?;
        let produced_before = self.samples.get(&request_id).map_or(0, |(_, n)| *n);
        let eos = !rule.params.ignore_eos && token == self.info.eos_token_id;
        let stop_token = (rule.params.stop_token_ids.contains(&token)
            && !(produced_before == 0 && rule.prompt_last == Some(token)))
        .then_some(token);
        let produced = produced_before + 1;
        self.samples.insert(request_id, (token, produced));
        let length =
            produced >= rule.max_tokens || rule.prompt_len + produced >= rule.max_model_len;
        if eos || stop_token.is_some() || length {
            self.finished.insert(request_id);
        }
        Ok(Sample {
            index,
            request_id,
            token,
            eos,
            stop_token,
            rng,
        })
    }
}
