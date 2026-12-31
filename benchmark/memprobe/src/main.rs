//! slm-engine's memory under the pod's limit: N concurrent requests, each with a long prompt and 64 output tokens.
//!
//! Usage: memprobe <mode: distinct|shared> <requests> <model path or owner/repo@commit:file>
//! Prompts come from ../prompts/probe-<mode>.txt: one prompt per line, cut to 2,048 tokens; `shared` gives every
//! request the same prompt with a different suffix, `distinct` a different prompt each (the memory worst case).
//! Prints the engine's own accounting (weights, cache pool, step buffers) and the process's peak resident size.

use std::io::BufRead;
use std::time::Instant;

use slm_engine::config::Config;
use slm_engine::engine::AsyncLLM;
use slm_engine::gguf::Gguf;
use slm_engine::hub;
use slm_engine::models;
use slm_engine::models::qwen35::MODEL_QWEN3_5_0_8B;
use slm_engine::sampling::SamplingParams;
use slm_engine::tokenizer::Tokenizer;
use slm_engine::weights::Weights;

const MEMORY_LIMIT_BYTES: u64 = 1 << 30;

fn rss_mib() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage writes a rusage struct into the uninitialized space.
    unsafe {
        libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
    }
    // SAFETY: getrusage initialised the struct.
    let usage = unsafe { usage.assume_init() };
    // macOS reports bytes, Linux kilobytes.
    #[cfg(target_os = "macos")]
    let bytes = usage.ru_maxrss as u64;
    #[cfg(not(target_os = "macos"))]
    let bytes = usage.ru_maxrss as u64 * 1024;
    bytes / (1 << 20)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("distinct");
    let requests: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let model = args.get(3).cloned().unwrap_or_else(|| MODEL_QWEN3_5_0_8B.to_string());
    let prompts: Vec<String> = std::io::BufReader::new(std::fs::File::open(format!("prompts/probe-{mode}.txt"))?)
        .lines()
        .map(|line| line.expect("a prompt line"))
        .collect();
    let prompts: Vec<String> = if mode == "shared" {
        (0..requests).map(|i| format!("{} Question {i}: In one sentence, what is the main point of the passage above?", prompts[0])).collect()
    } else {
        prompts.into_iter().take(requests).collect()
    };

    let path = hub::model_path(&model)?;
    let gguf = Gguf::open(&path)?;
    let weights = Weights::from_gguf(&gguf)?;
    let model = models::from_config(models::ModelConfig::from_gguf(&gguf)?, &weights)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    drop(gguf);
    let config = Config { memory_limit_bytes: Some(MEMORY_LIMIT_BYTES), ..Config::default() };
    let mut engine = AsyncLLM::new(model, tokenizer, &config)?;
    let memory = engine.memory();
    let resolved = engine.config();
    let mib = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);
    println!(
        "engine accounting: weights {:.0} MiB, cache pool {:.0} MiB ({} blocks of {} B), step buffers {:.0} MiB; max_model_len {} tokens, max_num_seqs {}, step budget {} tokens",
        mib(memory.model_bytes), mib(memory.cache_bytes), resolved.cache.num_blocks, resolved.cache.bytes_per_block, mib(memory.step_bytes), resolved.scheduler.max_model_len, resolved.scheduler.max_num_seqs, resolved.scheduler.max_num_batched_tokens
    );
    println!("process peak RSS after load: {} MiB", rss_mib());

    let params = SamplingParams { temperature: 0.0, max_tokens: 64, ignore_eos: true, ..SamplingParams::default() };
    let start = Instant::now();
    let collectors: Vec<_> = prompts.iter().map(|prompt| engine.add_request(prompt, params.clone())).collect::<Result<_, _>>()?;
    let mut first_token = Vec::new();
    for (i, collector) in collectors.iter().enumerate() {
        let t = Instant::now();
        let mut output = engine.get(collector)?; // the first output is the first token
        println!("request {i}: first token after {:.1} s", t.elapsed().as_secs_f64());
        while !output.finished {
            output = engine.get(collector)?;
        }
        println!(
            "request {i}: {} prompt tokens, {} cached at admission, {} output tokens, finished {:?} after {:.1} s",
            output.prompt_token_ids.len(), output.num_cached_tokens, output.outputs[0].token_ids.len(), output.outputs[0].finish_reason, t.elapsed().as_secs_f64()
        );
    }
    let _ = first_token;
    println!(
        "all {requests} requests done in {:.1} s; process peak RSS {} MiB against the {} MiB limit",
        start.elapsed().as_secs_f64(), rss_mib(), MEMORY_LIMIT_BYTES >> 20
    );
    Ok(())
}
