use crate::engine::cache_layout;
use crate::error::Error;
use crate::error::Result;
use crate::kernels::CacheFormat;
use crate::kernels::default_count;
use crate::models::Model;
use log::LevelFilter;
use std::path::PathBuf;

/// A private, temporary prefix store on the filesystem containing `directory`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalSsdConfig {
    pub directory: PathBuf,
    /// Hard file size limit, rounded down to whole pool blocks.
    pub capacity_bytes: u64,
}

impl LocalSsdConfig {
    pub(crate) fn window(block_bytes: usize) -> usize {
        ((4 << 20) / block_bytes).clamp(1, 16)
    }

    pub(crate) fn buffer_bytes(block_bytes: usize) -> Option<usize> {
        block_bytes.checked_mul(2 * Self::window(block_bytes))
    }

    pub(crate) fn slots(&self, block_bytes: usize) -> Result<u64> {
        let slots = self
            .capacity_bytes
            .checked_div(block_bytes as u64)
            .unwrap_or(0);
        if slots == 0
            || self.capacity_bytes > i64::MAX as u64
            || self.directory.as_os_str().is_empty()
        {
            return Err(Error::Config(
                "local_ssd needs a directory and space for at least one block".into(),
            ));
        }
        Ok(slots)
    }
}

/// What the client sets. A field left as `None` is derived from the model and the machine's
/// memory limit, as vLLM v1 derives its settings.
#[derive(Debug, Clone, Default)]
pub struct Config {
    /// Prompt and output together, bounded by the model's context and the cache capacity.
    pub max_model_len: Option<u32>,
    /// The most tokens one step reads over all sequences. Default: as many as the step buffers
    /// can hold in a share of the memory left after the model, and at least `max_num_seqs`.
    pub max_num_batched_tokens: Option<usize>,
    /// The most sequences that run at once. Default: 4.
    pub max_num_seqs: Option<usize>,
    /// Optional front-end limit on unfinished requests, waiting and running.
    pub max_num_queued_reqs: Option<usize>,
    /// Optional limit on prompt tokens waiting for their first result.
    pub max_num_queued_tokens: Option<usize>,
    /// The most tokens a step reads of one prompt while other sequences run; a prompt that is
    /// alone in a step is not capped. Default: 8.
    pub long_prefill_token_threshold: Option<usize>,
    /// Tokens per key/value page before the groups' pages are unified; the key/value block of
    /// the pool is a multiple of it. Default: 16.
    pub block_size: Option<usize>,
    /// Storage for attention keys and values. Defaults to Q4 for head dimensions
    /// divisible by 16, otherwise F16. Explicit Q4 requires a whole number of groups.
    pub kv_cache_dtype: Option<CacheFormat>,
    /// Keeps full key/value blocks and the state at block boundaries for later requests that
    /// start with the same tokens. Default: on.
    pub enable_prefix_caching: Option<bool>,
    /// Also keeps the state at a shared-prefix junction, where an earlier request with the
    /// same tokens stopped beyond what this one can resume from. A long cold prompt may
    /// leave one earlier checkpoint across the pool until a junction is known. Under
    /// pressure this fallback leaves before the least recently used regular checkpoint.
    /// Enabled by default with `enable_prefix_caching` and requires it.
    pub enable_mamba_shared_prefix_checkpoint: Option<bool>,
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
    /// Enables the local_ssd connector. Cannot be combined with another connector.
    pub local_ssd: Option<LocalSsdConfig>,
    /// The prefix before every metric name, with vLLM v1's name after it. Default: `slm:`.
    pub metrics_prefix: Option<String>,
    /// The level the engine logs at. Default: none, which leaves logging to the program.
    pub log_level: Option<LevelFilter>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    pub cache: CacheConfig,
    pub scheduler: SchedulerConfig,
    pub num_threads: usize,
    pub kv_connector: Option<String>,
    /// Enables the local_ssd connector. Cannot be combined with another connector.
    pub local_ssd: Option<LocalSsdConfig>,
    pub metrics_prefix: String,
    pub log_level: LevelFilter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// Bytes in one block of the pool. Every group of layers draws its blocks from this one pool, so a
    /// block has the same size whether it holds key/value rows or a recurrent state.
    pub bytes_per_block: usize,
    pub block_size: usize,
    pub kv_cache_dtype: CacheFormat,
    pub num_blocks: usize,
    pub enable_prefix_caching: bool,
    /// Whether the state at a shared-prefix junction is kept, which needs the local prefix
    /// cache. As vLLM's `CacheConfig.enable_mamba_shared_prefix_checkpoint`.
    pub enable_mamba_shared_prefix_checkpoint: bool,
}

impl CacheConfig {
    /// Only the two live state pages per group reduce the length a sequence can
    /// reach alone. A checkpoint can be reclaimed under pressure.
    pub(crate) fn resolve_model_len(
        &self,
        blocks_per_state: usize,
        requested: Option<u32>,
    ) -> Result<u32> {
        let capacity = blocks_per_state
            .checked_mul(2)
            .and_then(|state| self.num_blocks.checked_sub(state))
            .and_then(|blocks| blocks.checked_mul(self.block_size))
            .ok_or_else(|| Error::Config("invalid cache capacity".into()))?;
        if let Some(len) = requested
            && len as usize > capacity
        {
            return Err(Error::Config(format!(
                "max_model_len {len} is above the {capacity} tokens one sequence holds in this pool"
            )));
        }
        if capacity < 2 {
            return Err(Error::Config(
                "max_model_len must leave room for a generated token".into(),
            ));
        }
        Ok(requested.unwrap_or_else(|| u32::try_from(capacity).unwrap_or(u32::MAX)))
    }
}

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
    /// goes to the cache pool, whose blocks all have the same size.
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
        let enable_prefix_caching = self.enable_prefix_caching.unwrap_or(true);
        // The junction checkpoint is part of the local prefix cache, so it follows it unless
        // the client says otherwise.
        let enable_mamba_shared_prefix_checkpoint = self
            .enable_mamba_shared_prefix_checkpoint
            .unwrap_or(enable_prefix_caching);
        if enable_mamba_shared_prefix_checkpoint && !enable_prefix_caching {
            return Err(Error::Config(
                "enable_mamba_shared_prefix_checkpoint needs enable_prefix_caching".into(),
            ));
        }
        let log_level = self.log_level.unwrap_or(LevelFilter::Warn);
        let metrics_prefix = self.metrics_prefix.clone().unwrap_or_else(|| "slm:".into());
        if !metrics_prefix
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
        {
            return Err(Error::Config(format!(
                "metrics_prefix `{metrics_prefix}` holds a character outside letters, digits, `_` and `:`"
            )));
        }
        let long_prefill_token_threshold = self
            .long_prefill_token_threshold
            .unwrap_or(DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD);

        if max_model_len < 2 || info.step_bytes_per_token == 0 || info.vocab_size == 0 {
            return Err(Error::Config(
                "invalid context, step or vocabulary dimensions".into(),
            ));
        }
        let overflow = || Error::Config("engine dimensions exceed the addressable range".into());
        let fixed = (max_num_seqs as u64)
            .checked_mul(u64::from(info.vocab_size) * 4)
            .and_then(|n| n.checked_add(info.model_bytes))
            .and_then(|n| n.checked_add(RUNTIME_ALLOWANCE_BYTES))
            .ok_or_else(overflow)?;
        let rest = usable
            .checked_sub(fixed)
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
        if max_num_batched_tokens > u32::MAX as usize {
            return Err(overflow());
        }
        let buffers = max_num_batched_tokens
            .checked_mul(info.step_bytes_per_token)
            .ok_or_else(overflow)? as u64;
        let mut cache_bytes = rest.checked_sub(buffers).ok_or_else(|| {
            Error::Config(format!(
                "the step buffers of {buffers} bytes do not fit in the {rest} bytes left"
            ))
        })?;

        let (layout, groups) = cache_layout(&specs, block_size, self.kv_cache_dtype)?;
        let bytes_per_block = layout.pool_block_bytes().ok_or_else(overflow)?;
        let pages = groups
            .iter()
            .try_fold(0usize, |n, g| n.checked_add(g.blocks_per_page))
            .ok_or_else(overflow)?;
        let mut kv_connector = self.kv_connector.clone();
        if let Some(ssd) = &self.local_ssd {
            if kv_connector
                .as_deref()
                .is_some_and(|name| name != "local_ssd")
            {
                return Err(Error::Config(
                    "local_ssd conflicts with another KV connector".into(),
                ));
            }
            kv_connector = Some("local_ssd".into());
            let slots = ssd.slots(bytes_per_block)?;
            if slots <= pages as u64 {
                return Err(Error::Config(
                    "local_ssd must fit a KV block and its recurrent state".into(),
                ));
            }
            let buffers = LocalSsdConfig::buffer_bytes(bytes_per_block).ok_or_else(overflow)?;
            cache_bytes = cache_bytes.checked_sub(buffers as u64).ok_or_else(|| {
                Error::Config("local_ssd transfer buffers do not fit in memory".into())
            })?;
        } else if kv_connector.as_deref() == Some("local_ssd") {
            return Err(Error::Config(
                "local_ssd needs a directory and capacity_bytes".into(),
            ));
        }
        let num_blocks = (cache_bytes / bytes_per_block as u64) as usize;
        // A sequence holds two live state pages per state group, the page it keeps at a block
        // boundary, and at least one key/value block.
        let least_blocks = pages
            .checked_mul(3)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(max_num_seqs))
            .ok_or_else(overflow)?;
        if num_blocks > u32::MAX as usize || cache_bytes > isize::MAX as u64 {
            return Err(overflow());
        }
        if num_blocks < least_blocks {
            return Err(Error::Config(format!(
                "the {cache_bytes} bytes left for the cache hold {num_blocks} blocks of {bytes_per_block} bytes; {least_blocks} are needed for {max_num_seqs} sequences"
            )));
        }

        let cache = CacheConfig {
            bytes_per_block,
            block_size,
            kv_cache_dtype: layout.format,
            num_blocks,
            enable_prefix_caching,
            enable_mamba_shared_prefix_checkpoint,
        };
        let max_model_len = max_model_len.min(cache.resolve_model_len(pages, self.max_model_len)?);

        let available = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let num_threads = self.num_threads.unwrap_or_else(|| default_count(available));
        if num_threads == 0 {
            return Err(Error::Config("num_threads must be positive".into()));
        }
        Ok(EngineConfig {
            num_threads,
            kv_connector,
            local_ssd: self.local_ssd.clone(),
            metrics_prefix,
            log_level,
            cache,
            scheduler: SchedulerConfig {
                max_model_len,
                max_num_batched_tokens,
                max_num_seqs,
                long_prefill_token_threshold,
            },
        })
    }
}

pub fn cgroup_memory_limit() -> Option<u64> {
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
            name: "fake".into(),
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
            self.0.clone()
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
        let (layout, groups) = cache_layout(&specs(), 16, Some(CacheFormat::F16)).unwrap();
        assert_eq!(layout.pool_block_bytes(), Some(196_608));
        assert_eq!(groups.len(), 18);
        assert!(groups.iter().all(|g| g.blocks_per_page == 6));
        let (layout, groups) = cache_layout(&specs()[..1], 16, Some(CacheFormat::F16)).unwrap();
        assert_eq!(layout.pool_block_bytes(), Some(196_608));
        assert!(groups.is_empty());
        assert!(cache_layout(&specs(), usize::MAX, Some(CacheFormat::F16)).is_err());
        assert!(cache_layout(&all_layers_in_one_group(), 16, Some(CacheFormat::F16)).is_err());
    }

    #[test]
    fn sizes_one_pool_from_the_memory_limit() {
        let config = resolve(&one_gibibyte()).unwrap();
        assert_eq!(config.cache.kv_cache_dtype, CacheFormat::Q4);
        assert_eq!(config.cache.bytes_per_block, 61_440);
        assert_eq!(config.cache.block_size, 16);
        assert!(config.scheduler.max_num_batched_tokens >= 16, "{config:?}");
        let f16 = resolve(&Config {
            kv_cache_dtype: Some(CacheFormat::F16),
            ..one_gibibyte()
        })
        .unwrap();
        assert_eq!(f16.cache.bytes_per_block, 196_608);
        assert!(config.cache.num_blocks >= 3 * f16.cache.num_blocks);
        // Two live state pages per group. Boundary pages are reclaimable.
        for (resolved, blocks) in [(&config, 19), (&f16, 6)] {
            assert_eq!(
                resolved.scheduler.max_model_len as usize,
                (resolved.cache.num_blocks - 2 * 18 * blocks) * 16
            );
        }
        assert_eq!(config.scheduler.max_num_seqs, 4);
        assert_eq!(config.scheduler.long_prefill_token_threshold, 8);
        assert!(config.num_threads >= 1);
    }

    #[test]
    fn one_sequence_capacity_derives_and_limits_max_model_len() {
        // A model small enough that the 64 MiB runtime allowance decides the pool.
        let tiny = Fake(
            ModelInfo {
                name: "tiny".into(),
                context_length: 8192,
                eos_token_id: 3,
                vocab_size: 16,
                step_bytes_per_token: 16,
                model_bytes: 0,
            },
            vec![CacheSpec::FullAttention {
                layers: 1,
                kv_heads: 1,
                head_dim: 2,
            }],
        );
        let memory = Config {
            memory_limit_bytes: Some(74_600_000),
            max_num_batched_tokens: Some(4),
            ..Config::default()
        };
        // No state groups, so every block holds key/value rows.
        let config = memory.resolve(&tiny).unwrap();
        assert_eq!(config.cache.kv_cache_dtype, CacheFormat::F16);
        assert!(
            Config {
                kv_cache_dtype: Some(CacheFormat::Q4),
                ..memory.clone()
            }
            .resolve(&tiny)
            .is_err()
        );
        let capacity = config.cache.num_blocks * config.cache.block_size;
        assert_eq!(config.scheduler.max_model_len as usize, capacity);
        assert!((2..8192).contains(&capacity), "{config:?}");
        let error = Config {
            max_model_len: Some(4096),
            ..memory
        }
        .resolve(&tiny)
        .err()
        .unwrap()
        .to_string();
        assert!(
            error.contains("4096") && error.contains(&capacity.to_string()),
            "{error}"
        );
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
    fn refuses_the_shared_prefix_checkpoint_without_prefix_caching() {
        let config = Config {
            memory_limit_bytes: Some(1 << 30),
            enable_prefix_caching: Some(false),
            enable_mamba_shared_prefix_checkpoint: Some(true),
            ..Config::default()
        };
        assert_eq!(
            resolve(&config).err().unwrap().to_string(),
            "config: enable_mamba_shared_prefix_checkpoint needs enable_prefix_caching"
        );
        let config = Config {
            enable_mamba_shared_prefix_checkpoint: Some(true),
            ..one_gibibyte()
        };
        assert!(
            resolve(&config)
                .unwrap()
                .cache
                .enable_mamba_shared_prefix_checkpoint
        );
        assert!(
            !resolve(&Config {
                enable_mamba_shared_prefix_checkpoint: Some(false),
                ..one_gibibyte()
            })
            .unwrap()
            .cache
            .enable_mamba_shared_prefix_checkpoint
        );
        assert!(
            resolve(&one_gibibyte())
                .unwrap()
                .cache
                .enable_mamba_shared_prefix_checkpoint
        );
    }

    #[test]
    fn refuses_a_metric_prefix_outside_the_name_alphabet() {
        let config = Config {
            metrics_prefix: Some("slm-".into()),
            ..one_gibibyte()
        };
        assert_eq!(
            resolve(&config).err().unwrap().to_string(),
            "config: metrics_prefix `slm-` holds a character outside letters, digits, `_` and `:`"
        );
        assert_eq!(resolve(&one_gibibyte()).unwrap().metrics_prefix, "slm:");
        assert_eq!(
            resolve(&Config {
                metrics_prefix: Some("vllm:".into()),
                ..one_gibibyte()
            })
            .unwrap()
            .metrics_prefix,
            "vllm:"
        );
        assert_eq!(
            resolve(&Config {
                metrics_prefix: Some(String::new()),
                ..one_gibibyte()
            })
            .unwrap()
            .metrics_prefix,
            ""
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
