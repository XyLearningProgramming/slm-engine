//! The KV connector without a model: a mock model whose forward writes each sequence's last
//! token into the cache blocks its step touches, so a block the connector stored and loaded
//! back can be told from one the model never ran. The engine core runs in process.

use log::LevelFilter;
use log::Log;
use log::Metadata;
use log::Record;
use slm_engine::config::Config;
use slm_engine::engine::CacheSpec;
use slm_engine::engine::CacheStore;
use slm_engine::engine::EngineCore;
use slm_engine::engine::EngineCoreRequest;
use slm_engine::engine::ForwardContext;
use slm_engine::engine::KVCacheManager;
use slm_engine::engine::kv_connector;
use slm_engine::models::Model;
use slm_engine::models::ModelInfo;
use slm_engine::sampling::SamplingParams;
use std::sync::Arc;
use std::sync::Mutex;

/// Two attention layers of one key/value head of size 256 (a 1,024-byte page per layer, so a
/// block of 2,048 bytes holds four tokens) and one recurrent state layer of 2,048 bytes, whose
/// state page spans one block.
struct MockModel;

impl Model for MockModel {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            context_length: 1024,
            eos_token_id: u32::MAX,
            vocab_size: 4,
            step_bytes_per_token: 8,
            model_bytes: 0,
        }
    }

    fn cache_specs(&self) -> Vec<CacheSpec> {
        vec![
            CacheSpec::FullAttention {
                layers: 2,
                kv_heads: 1,
                head_dim: 256,
            },
            CacheSpec::RecurrentState {
                layers: 1,
                bytes_per_sequence: 2048,
            },
        ]
    }

    /// Writes the last token of each sequence into the first byte of every key page of its
    /// blocks and into the state page it writes, and gives each row of logits a fixed answer.
    fn forward(&mut self, ctx: &ForwardContext, caches: &mut CacheStore<'_>, logits: &mut [f32]) {
        let page = caches.layout().block_bytes();
        for b in 0..ctx.sequences() {
            let token = ctx.tokens[ctx.queries[b + 1] as usize - 1] as u8;
            let (k, v) = caches.kv(0);
            for &block in ctx.block_table(b) {
                let at = block as usize * page;
                k[at] = token;
                v[at] = token;
            }
            let (_, write) = caches.state_pair(
                0,
                0,
                ctx.state_blocks_of(b, 0).0,
                ctx.state_blocks_of(b, 0).1,
            );
            for piece in write {
                for value in piece.iter_mut() {
                    *value = f32::from(token);
                }
            }
        }
        for row in logits.chunks_mut(4) {
            row.copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }
    }
}

fn config(blocks: usize, connector: Option<&str>, prefix_caching: bool) -> Config {
    // Enough for the runtime allowance and a pool of at least `blocks` blocks.
    let memory = (blocks * 2048 + (160 << 20)) as u64;
    Config {
        memory_limit_bytes: Some(memory),
        max_num_batched_tokens: Some(4),
        max_num_seqs: Some(2),
        block_size: Some(4),
        enable_prefix_caching: Some(prefix_caching),
        kv_connector: connector.map(str::to_string),
        ..Config::default()
    }
}

fn core(blocks: usize, connector: Option<&str>, prefix_caching: bool) -> EngineCore {
    let config = config(blocks, connector, prefix_caching)
        .resolve(&MockModel)
        .unwrap();
    EngineCore::new(Box::new(MockModel), config).unwrap()
}

fn request(id: u64, prompt: Vec<u32>) -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: id,
        prompt_token_ids: prompt,
        params: SamplingParams {
            temperature: 0.0,
            max_tokens: 2,
            ..SamplingParams::default()
        },
    }
}

/// Steps the core until the request finished and returns its tokens and the tokens a cache
/// or a store spared it.
fn to_the_end(core: &mut EngineCore, id: u64) -> (Vec<u32>, usize) {
    let mut tokens = Vec::new();
    let mut cached = None;
    for _ in 0..64 {
        for output in core.step().unwrap().outputs {
            if output.request_id == id {
                tokens.extend(output.new_token_ids);
                cached = cached.or(Some(output.num_cached_tokens));
            }
        }
        if let (Some(cached), 2) = (cached, tokens.len()) {
            return (tokens, cached);
        }
    }
    panic!("the request did not finish");
}

#[test]
fn the_store_serves_a_repeated_prompt_with_the_local_cache_off() {
    let prompt = (1..=12).collect::<Vec<u32>>();
    let mut core = core(32, Some("memory_store"), false);
    core.add_request(request(0, prompt.clone())).unwrap();
    let (_, cached) = to_the_end(&mut core, 0);
    assert_eq!(cached, 0);

    // A prompt that starts with the same tokens: the store holds its first three blocks and
    // the state at that boundary, so the request starts from twelve tokens read. An identical
    // prompt cannot be served, since its last token is always read again for its logits and
    // the state before it was never kept.
    let longer = prompt.iter().copied().chain(13..=16).collect::<Vec<u32>>();
    core.add_request(request(1, longer.clone())).unwrap();
    let (second, cached) = to_the_end(&mut core, 1);
    assert_eq!(cached, 12);
    core.add_request(request(2, longer)).unwrap();
    let (again, cached) = to_the_end(&mut core, 2);
    assert_eq!(cached, 12);
    assert_eq!(again, second);
}

#[test]
fn the_local_cache_does_the_same_without_a_connector() {
    let prompt = (1..=12).collect::<Vec<u32>>();
    let mut core = core(32, None, true);
    core.add_request(request(0, prompt.clone())).unwrap();
    let (_, cached) = to_the_end(&mut core, 0);
    assert_eq!(cached, 0);
    let longer = prompt.iter().copied().chain(13..=16).collect::<Vec<u32>>();
    core.add_request(request(1, longer.clone())).unwrap();
    let (second, cached) = to_the_end(&mut core, 1);
    assert_eq!(cached, 12);
    core.add_request(request(2, longer)).unwrap();
    let (again, cached) = to_the_end(&mut core, 2);
    assert_eq!(cached, 12);
    assert_eq!(again, second);
}

#[test]
fn without_either_the_repeated_prompt_is_read_again() {
    let prompt = (1..=12).collect::<Vec<u32>>();
    let mut core = core(32, None, false);
    core.add_request(request(0, prompt.clone())).unwrap();
    to_the_end(&mut core, 0);
    core.add_request(request(1, prompt)).unwrap();
    let (_, cached) = to_the_end(&mut core, 1);
    assert_eq!(cached, 0);
}

#[test]
fn an_unknown_connector_name_is_refused() {
    let config = config(32, Some("no_such_store"), true)
        .resolve(&MockModel)
        .unwrap();
    let error = kv_connector::build(&config)
        .err()
        .expect("the name is not registered");
    assert!(error.to_string().contains("no_such_store"), "{error}");
}

#[test]
fn a_block_round_trips_through_the_cache_bytes() {
    let config = config(8, None, false).resolve(&MockModel).unwrap();
    let (_cache, bytes) =
        KVCacheManager::new(&MockModel.cache_specs(), &config.cache, false).unwrap();
    let mut bytes = bytes;
    let block: Vec<u8> = (0..bytes.bytes_per_block())
        .map(|i| (i * 7 % 251) as u8)
        .collect();
    bytes.write_block(3, &block);
    assert_eq!(bytes.read_block(3), block);
    assert_ne!(bytes.read_block(4), block);
}

#[test]
fn a_store_alone_keeps_state_where_a_chunked_prompt_ends() {
    // Steps of six tokens with blocks of four end off block boundaries unless the scheduler
    // cuts them there, and the store holds the state only at a boundary a step ended on.
    let mut config = config(32, Some("memory_store"), false)
        .resolve(&MockModel)
        .unwrap();
    config.scheduler.max_num_batched_tokens = 6;
    let mut core = EngineCore::new(Box::new(MockModel), config).unwrap();
    let prompt = (1..=10).collect::<Vec<u32>>();
    core.add_request(request(0, prompt.clone())).unwrap();
    let (_, cached) = to_the_end(&mut core, 0);
    assert_eq!(cached, 0);

    let shared = prompt[..8]
        .iter()
        .copied()
        .chain(20..=23)
        .collect::<Vec<u32>>();
    core.add_request(request(1, shared)).unwrap();
    let (_, cached) = to_the_end(&mut core, 1);
    assert_eq!(cached, 8);
}

/// A logger that keeps the messages it receives.
struct Capture(Arc<Mutex<Vec<String>>>);

impl Log for Capture {
    fn enabled(&self, _: &Metadata) -> bool {
        true
    }

    fn log(&self, record: &Record) {
        self.0.lock().unwrap().push(record.args().to_string());
    }

    fn flush(&self) {}
}

#[test]
fn a_step_is_logged_only_at_the_debug_level() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    log::set_boxed_logger(Box::new(Capture(lines.clone()))).unwrap();
    let prompt = (1..=8).collect::<Vec<u32>>();

    log::set_max_level(LevelFilter::Warn);
    let mut core = core(32, None, false);
    core.add_request(request(0, prompt.clone())).unwrap();
    to_the_end(&mut core, 0);
    assert!(lines.lock().unwrap().is_empty(), "{lines:?}");

    let mut config = config(32, None, false).resolve(&MockModel).unwrap();
    config.log_level = LevelFilter::Debug;
    log::set_max_level(LevelFilter::Warn);
    let mut core = EngineCore::new(Box::new(MockModel), config).unwrap();
    core.add_request(request(1, prompt)).unwrap();
    to_the_end(&mut core, 1);
    assert_eq!(log::max_level(), LevelFilter::Debug);
    let lines = lines.lock().unwrap().clone();
    let steps = lines
        .iter()
        .filter(|line| line.starts_with("step: "))
        .count();
    assert!(steps >= 2, "{steps} step lines: {lines:?}");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("request 1 finished: ")),
        "{lines:?}"
    );
}
