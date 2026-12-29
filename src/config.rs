use crate::engine::CacheSpec;
use crate::error::Error;
use crate::error::Result;
use crate::kernels::CacheFormat;
use crate::kernels::default_count;
use crate::models::Model;

/// What the client sets. A field left as `None` is derived from the model and the machine's
/// memory limit, as vLLM v1 derives its settings.
#[derive(Debug, Clone, Default)]
pub struct Config {
    /// The longest sequence, prompt and output together. Default: the model's context length.
    pub max_model_len: Option<u32>,
    /// The most tokens one step reads over all sequences. Default: as many as the step buffers
    /// can hold in a share of the memory left after the model, and at least `max_num_seqs`.
    pub max_num_batched_tokens: Option<usize>,
    /// The most sequences that run at once. Default: 4.
    pub max_num_seqs: Option<usize>,
    /// The most tokens a step reads of one prompt while other sequences run; a prompt that is
    /// alone in a step is not capped. Default: 8.
    pub long_prefill_token_threshold: Option<usize>,
    /// Tokens per key/value page before the groups' pages are unified; the key/value block of
    /// the pool is a multiple of it. Default: 16.
    pub block_size: Option<usize>,
    /// The storage format of the key/value cache. Default: 16-bit.
    pub kv_cache_dtype: Option<CacheFormat>,
    /// Keeps full key/value blocks and the state at block boundaries for later requests that
    /// start with the same tokens. Default: on.
    pub enable_prefix_caching: Option<bool>,
    /// The memory the process may use. Default: the cgroup limit; an error where none is set.
    pub memory_limit_bytes: Option<u64>,
    /// The share of the memory limit the engine may use. Default: 0.9.
    pub memory_utilization: Option<f64>,
    /// Threads the model's operations are split over. Default: the CPU quota of the process's
    /// cgroup, else the CPUs available to it.
    pub num_threads: Option<usize>,
    /// The KV connector by its registered name, which keeps cache blocks in a store outside the
    /// engine; none by default.
    pub kv_connector: Option<String>,
}

/// The settings the engine runs with, after `Config` is reconciled with the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    pub cache: CacheConfig,
    pub scheduler: SchedulerConfig,
    /// Threads the model's operations are split over.
    pub num_threads: usize,
    /// The KV connector's name, when one is set.
    pub kv_connector: Option<String>,
}

/// The cache pool, sized from the memory limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// Bytes in one block of the pool. Every group of layers draws its blocks from this one
    /// pool, so a block has the same size whether it holds key/value rows or a sequence's
    /// recurrent state.
    pub bytes_per_block: usize,
    /// Tokens of key/value rows in one block.
    pub block_size: usize,
    pub kv_cache_dtype: CacheFormat,
    /// Blocks in the pool, over all sequences and all groups of layers.
    pub num_blocks: usize,
    pub enable_prefix_caching: bool,
}

/// The step budget and the limits of a sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub max_model_len: u32,
    pub max_num_batched_tokens: usize,
    pub max_num_seqs: usize,
    pub long_prefill_token_threshold: usize,
}

const DEFAULT_MAX_NUM_SEQS: usize = 4;
const DEFAULT_BLOCK_SIZE: usize = 16;
const DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD: usize = 8;
const DEFAULT_MEMORY_UTILIZATION: f64 = 0.9;
/// The share of the memory left after the model, the logits rows and the runtime allowance
/// that the step buffers may take when the step budget is derived.
const STEP_BUFFER_SHARE: f64 = 0.125;
/// Memory for everything that is neither the model, a cache block nor a step buffer.
const RUNTIME_ALLOWANCE_BYTES: u64 = 64 << 20;

impl Config {
    /// Reconciles the client's settings with the model. What is left of the usable memory
    /// after the model weights, the logits rows, the runtime allowance and the step buffers
    /// goes to the cache pool, whose blocks all have the same size (see `unify_pages`).
    pub fn resolve(&self, model: &dyn Model) -> Result<EngineConfig> {
        let info = model.info();
        let specs = model.cache_specs();
        let limit = self
            .memory_limit_bytes
            .or_else(cgroup_memory_limit)
            .ok_or_else(|| {
                Error::Config(
                    "no memory limit is set for this process; set memory_limit_bytes".into(),
                )
            })?;
        let utilization = self
            .memory_utilization
            .unwrap_or(DEFAULT_MEMORY_UTILIZATION);
        if !(0.0 < utilization && utilization <= 1.0) {
            return Err(Error::Config(format!(
                "memory_utilization {utilization} is not between 0 and 1"
            )));
        }
        let usable = (limit as f64 * utilization) as u64;

        let max_model_len = match self.max_model_len {
            Some(len) if len > info.context_length => {
                return Err(Error::Config(format!(
                    "max_model_len {len} is above the model's context length of {}",
                    info.context_length
                )));
            }
            Some(len) => len,
            None => info.context_length,
        };
        let max_num_seqs = self.max_num_seqs.unwrap_or(DEFAULT_MAX_NUM_SEQS);
        let block_size = self.block_size.unwrap_or(DEFAULT_BLOCK_SIZE);
        if max_num_seqs == 0 || block_size == 0 {
            return Err(Error::Config(
                "max_num_seqs and block_size must be above zero".into(),
            ));
        }
        let kv_cache_dtype = self.kv_cache_dtype.unwrap_or(CacheFormat::F16);
        let enable_prefix_caching = self.enable_prefix_caching.unwrap_or(true);
        let long_prefill_token_threshold = self
            .long_prefill_token_threshold
            .unwrap_or(DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD);

        let logits_bytes = (max_num_seqs * info.vocab_size as usize * 4) as u64;
        let rest = usable
            .checked_sub(info.model_bytes + logits_bytes + RUNTIME_ALLOWANCE_BYTES)
            .ok_or_else(|| Error::Config(format!(
                "the usable memory of {usable} bytes cannot hold the model, the logits rows and the runtime allowance"
            )))?;
        let max_num_batched_tokens = match self.max_num_batched_tokens {
            Some(tokens) => tokens,
            None => {
                let bytes = (rest as f64 * STEP_BUFFER_SHARE) as u64;
                (bytes / info.step_bytes_per_token as u64).max(max_num_seqs as u64) as usize
            }
        };
        if max_num_batched_tokens < max_num_seqs {
            return Err(Error::Config(format!(
                "max_num_batched_tokens {max_num_batched_tokens} is below max_num_seqs {max_num_seqs}; every decoding sequence needs one token per step"
            )));
        }
        let buffers = (max_num_batched_tokens * info.step_bytes_per_token) as u64;
        let cache_bytes = rest.checked_sub(buffers).ok_or_else(|| {
            Error::Config(format!(
                "the step buffers of {buffers} bytes do not fit in the {rest} bytes left"
            ))
        })?;

        let (block_size, bytes_per_block) = unify_pages(&specs, block_size, kv_cache_dtype)?;
        let num_blocks = (cache_bytes / bytes_per_block as u64) as usize;
        // A sequence holds two live state pages per state group, the page it keeps at a block
        // boundary, and at least one key/value block.
        let pages = state_pages(&specs, bytes_per_block);
        let least_blocks = max_num_seqs * (3 * pages + 1);
        if bytes_per_block == 0 || num_blocks < least_blocks {
            return Err(Error::Config(format!(
                "the {cache_bytes} bytes left for the cache hold {num_blocks} blocks of {bytes_per_block} bytes; {least_blocks} are needed for {max_num_seqs} sequences"
            )));
        }

        let available = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let num_threads = self.num_threads.unwrap_or_else(|| default_count(available));
        Ok(EngineConfig {
            num_threads,
            kv_connector: self.kv_connector.clone(),
            cache: CacheConfig {
                bytes_per_block,
                block_size,
                kv_cache_dtype,
                num_blocks,
                enable_prefix_caching,
            },
            scheduler: SchedulerConfig {
                max_model_len,
                max_num_batched_tokens,
                max_num_seqs,
                long_prefill_token_threshold,
            },
        })
    }
}

/// Sizes a pool block as one page of key/value rows of `block_size` tokens, over all the
/// model's attention layers. Every state group's page is split into whole blocks of that
/// size, so the key/value setting sets the block and a recurrent state takes several blocks.
/// Returns the key/value tokens per block and the bytes per block.
fn unify_pages(
    specs: &[CacheSpec],
    block_size: usize,
    kv_cache_dtype: CacheFormat,
) -> Result<(usize, usize)> {
    let kv_bytes_per_token: usize = specs
        .iter()
        .filter(|spec| matches!(spec, CacheSpec::FullAttention { .. }))
        .map(|spec| match *spec {
            CacheSpec::FullAttention {
                layers,
                kv_heads,
                head_dim,
            } => layers * kv_heads * head_dim * kv_cache_dtype.bytes_per_value() * 2,
            CacheSpec::RecurrentState { .. } => unreachable!(),
        })
        .sum();
    if kv_bytes_per_token == 0 {
        return Err(Error::Config(
            "the model has no attention layers, so the size of a cache block is not set".into(),
        ));
    }
    let bytes_per_block = block_size * kv_bytes_per_token;
    for spec in specs {
        if let CacheSpec::RecurrentState { layers, .. } = *spec {
            let slot = bytes_per_block / layers;
            if slot * layers != bytes_per_block || !slot.is_multiple_of(4) {
                return Err(Error::Config(format!(
                    "a block of {bytes_per_block} bytes cannot give each of {layers} state layers an equal share in whole 32-bit floats"
                )));
            }
        }
    }
    Ok((block_size, bytes_per_block))
}

/// The pool blocks one state page of each recurrent state group spans.
fn state_pages(specs: &[CacheSpec], bytes_per_block: usize) -> usize {
    specs
        .iter()
        .filter(|spec| matches!(spec, CacheSpec::RecurrentState { .. }))
        .map(|spec| match *spec {
            CacheSpec::RecurrentState {
                layers,
                bytes_per_sequence,
            } => (layers * bytes_per_sequence)
                .div_ceil(bytes_per_block)
                .max(1),
            CacheSpec::FullAttention { .. } => unreachable!(),
        })
        .sum()
}

/// The memory limit of the process's cgroup, when the operating system sets one.
fn cgroup_memory_limit() -> Option<u64> {
    let v2 = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
    let text = v2.trim();
    if text == "max" {
        return None;
    }
    text.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CacheSpec;
    use crate::engine::CacheStore;
    use crate::engine::ForwardContext;
    use crate::models::ModelInfo;

    fn info() -> ModelInfo {
        ModelInfo {
            context_length: 262_144,
            eos_token_id: 248_046,
            vocab_size: 248_320,
            step_bytes_per_token: 110_720,
            model_bytes: 497 << 20,
        }
    }

    fn specs() -> Vec<CacheSpec> {
        let mut specs = vec![CacheSpec::FullAttention {
            layers: 6,
            kv_heads: 2,
            head_dim: 256,
        }];
        for _ in 0..18 {
            specs.push(CacheSpec::RecurrentState {
                layers: 1,
                bytes_per_sequence: 1_122_304,
            });
        }
        specs
    }

    #[allow(dead_code)]
    fn all_layers_in_one_group() -> Vec<CacheSpec> {
        vec![
            CacheSpec::FullAttention {
                layers: 6,
                kv_heads: 2,
                head_dim: 256,
            },
            CacheSpec::RecurrentState {
                layers: 18,
                bytes_per_sequence: 1_122_304,
            },
        ]
    }

    struct Fake(ModelInfo, Vec<CacheSpec>);

    impl Model for Fake {
        fn info(&self) -> ModelInfo {
            self.0
        }

        fn cache_specs(&self) -> Vec<CacheSpec> {
            self.1.clone()
        }

        fn forward(&mut self, _: &ForwardContext, _: &mut CacheStore<'_>, _: &mut [f32]) {
            unreachable!()
        }
    }

    fn resolve(config: &Config) -> Result<EngineConfig> {
        config.resolve(&Fake(info(), specs()))
    }

    fn one_gibibyte() -> Config {
        Config {
            memory_limit_bytes: Some(1 << 30),
            ..Config::default()
        }
    }

    #[test]
    fn unifies_the_pages_of_a_hybrid_model() {
        // One 16-token page of key/value rows for six layers is 196,608 bytes: the block.
        assert_eq!(
            unify_pages(&specs(), 16, CacheFormat::F16).unwrap(),
            (16, 196_608)
        );
        // One delta layer's state of 1,122,304 bytes spans six such blocks.
        assert_eq!(state_pages(&specs(), 196_608), 18 * 6);
        // A model with attention layers only keeps the 16-token block and takes no state page.
        let attention = specs()[0];
        assert_eq!(
            unify_pages(&[attention], 16, CacheFormat::F16).unwrap(),
            (16, 196_608)
        );
        assert_eq!(state_pages(&[attention], 196_608), 0);
    }

    #[test]
    fn sizes_one_pool_from_the_memory_limit() {
        let config = resolve(&one_gibibyte()).unwrap();
        assert_eq!(config.cache.bytes_per_block, 196_608);
        assert_eq!(config.cache.block_size, 16);
        assert!(config.scheduler.max_num_batched_tokens >= 16, "{config:?}");
        // Four sequences hold 1,300 blocks; the pool has a little room left.
        assert!(config.cache.num_blocks >= 1_300, "{config:?}");
        assert_eq!(config.scheduler.max_model_len, 262_144);
        assert_eq!(config.scheduler.max_num_seqs, 4);
        assert_eq!(config.scheduler.long_prefill_token_threshold, 8);
        assert!(config.num_threads >= 1);
    }

    #[test]
    fn keeps_the_clients_settings_and_checks_them() {
        let config = Config {
            max_model_len: Some(4096),
            max_num_batched_tokens: Some(32),
            max_num_seqs: Some(2),
            block_size: Some(32),
            memory_limit_bytes: Some(1 << 30),
            ..Config::default()
        };
        let config = resolve(&config).unwrap();
        assert_eq!(config.scheduler.max_model_len, 4096);
        assert_eq!(config.scheduler.max_num_batched_tokens, 32);
        assert_eq!(config.scheduler.max_num_seqs, 2);
        assert_eq!(config.cache.block_size % 32, 0);
        assert!(config.cache.num_blocks >= 6, "{config:?}");

        let config = Config {
            max_model_len: Some(262_145),
            memory_limit_bytes: Some(1 << 30),
            ..Config::default()
        };
        assert_eq!(
            resolve(&config).err().unwrap().to_string(),
            "config: max_model_len 262145 is above the model's context length of 262144"
        );

        let config = Config {
            max_num_batched_tokens: Some(2),
            memory_limit_bytes: Some(1 << 30),
            ..Config::default()
        };
        assert!(
            resolve(&config)
                .err()
                .unwrap()
                .to_string()
                .contains("is below max_num_seqs")
        );

        assert!(
            resolve(&Config::default())
                .err()
                .unwrap()
                .to_string()
                .contains("no memory limit is set")
        );
    }

    #[test]
    fn refuses_when_the_model_does_not_fit() {
        let config = Config {
            memory_limit_bytes: Some(256 << 20),
            ..Config::default()
        };
        let err = resolve(&config).err().unwrap();
        assert!(err.to_string().contains("cannot hold the model"), "{err}");
    }

    #[test]
    fn refuses_a_pool_too_small_for_its_sequences() {
        let config = Config {
            memory_limit_bytes: Some(700 << 20),
            ..Config::default()
        };
        let err = resolve(&config).err().unwrap();
        assert!(
            err.to_string().contains("are needed for 4 sequences"),
            "{err}"
        );
    }
}
