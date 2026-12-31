use slm_engine::config::Config;
use slm_engine::engine::AsyncLLM;
use slm_engine::engine::CacheSpec;
use slm_engine::engine::CacheStore;
use slm_engine::engine::ForwardContext;
use slm_engine::kernels::CacheFormat;
use slm_engine::models::Model;
use slm_engine::models::ModelInfo;
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;

/// A model that echoes the token each step reads last, so a greedy request repeats its final
/// prompt token forever. Its head dimension is a multiple of 16, so its cache can be stored in
/// either format.
struct Echo;

impl Model for Echo {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            name: "echo".into(),
            context_length: 1024,
            eos_token_id: 3,
            vocab_size: 4,
            step_bytes_per_token: 8,
            model_bytes: 0,
        }
    }

    fn cache_specs(&self) -> Vec<CacheSpec> {
        vec![CacheSpec::FullAttention {
            layers: 1,
            kv_heads: 1,
            head_dim: 16,
        }]
    }

    fn forward(&mut self, ctx: &ForwardContext, _: &mut CacheStore<'_>, logits: &mut [f32]) {
        for (row, &i) in logits
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(ctx.logits_indices)
        {
            row[ctx.tokens[i as usize] as usize] = 1.0;
        }
    }
}

fn config(format: CacheFormat) -> Config {
    Config {
        max_num_batched_tokens: Some(8),
        block_size: Some(4),
        kv_cache_dtype: Some(format),
        memory_limit_bytes: Some(80 << 20),
        num_threads: Some(1),
        ..Config::default()
    }
}

fn engine(format: CacheFormat) -> AsyncLLM {
    AsyncLLM::new(Box::new(Echo), Tokenizer::test_vocab(), &config(format)).unwrap()
}

#[test]
fn a_q4_engine_runs_a_request_and_reuses_the_prefix_of_a_finished_one() {
    let mut llm = engine(CacheFormat::Q4);
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: 3,
        ..SamplingParams::default()
    };
    let first = llm.generate_all("abcabcabca", params.clone()).unwrap();
    assert_eq!(first.outputs[0].token_ids.len(), 3);
    assert_eq!(first.num_cached_tokens, 0);
    let second = llm
        .generate_all(
            "abcabcabca",
            SamplingParams {
                max_tokens: 2,
                ..params
            },
        )
        .unwrap();
    assert_eq!(second.outputs[0].token_ids.len(), 2);
    // The second request skipped the two full blocks it shares with the first.
    assert_eq!(second.num_cached_tokens, 8);
}

#[test]
fn a_q4_pool_holds_the_same_tokens_in_fewer_bytes() {
    let f16 = config(CacheFormat::F16).resolve(&Echo).unwrap();
    let q4 = config(CacheFormat::Q4).resolve(&Echo).unwrap();
    // One block holds four tokens of one head of 16 values in each half: 256 bytes at 16-bit
    // (both halves), 80 at 4-bit.
    assert_eq!(f16.cache.bytes_per_block, 256);
    assert_eq!(q4.cache.bytes_per_block, 80);
    assert_eq!(f16.scheduler.max_model_len, q4.scheduler.max_model_len);
    // A 4-bit block is 40 bytes where a 16-bit one is 128, so the same memory holds more blocks.
    assert!(q4.cache.num_blocks >= f16.cache.num_blocks * 3);

    let f16 = engine(CacheFormat::F16);
    let q4 = engine(CacheFormat::Q4);
    let (f16, q4) = (f16.memory(), q4.memory());
    println!(
        "echo engine memory, f16: model {} cache {} step {}; q4: model {} cache {} step {}",
        f16.model_bytes,
        f16.cache_bytes,
        f16.step_bytes,
        q4.model_bytes,
        q4.cache_bytes,
        q4.step_bytes
    );
    assert_eq!(f16.model_bytes, q4.model_bytes);
}
