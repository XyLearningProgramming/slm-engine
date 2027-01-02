# Using slm-engine

## Rust

Pass a finished prompt to `AsyncLLM`. For chat, apply the model's template in your application first. The library tokenizes the supplied text directly.

```rust
use slm_engine::{AsyncLLM, Config, Result, SamplingParams};
use slm_engine::gguf::Gguf;
use slm_engine::models::{self, ModelConfig};
use slm_engine::tokenizer::Tokenizer;
use slm_engine::weights::Weights;

fn main() -> Result<()> {
    let gguf = Gguf::open("model.gguf")?;
    let weights = Weights::from_gguf(&gguf)?;
    let model = models::from_config(ModelConfig::from_gguf(&gguf)?, &weights)?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    drop(gguf);

    let config = Config {
        num_threads: Some(2),
        memory_limit_bytes: Some(1 << 30),
        ..Config::default()
    };
    let mut engine = AsyncLLM::new(model, tokenizer, &config)?;
    let answer = engine.generate_all("The capital of France is", SamplingParams::default())?;
    println!("{}", answer.outputs[0].text);
    Ok(())
}
```

Use `generate` to stream output. Each update contains the text so far by default. Set `SamplingParams::output_kind` to `slm_engine::sampling::RequestOutputKind::Delta` for just the new text. For the request path, see [architecture](../benchmark/#architecture).

## CLI

```sh
cargo run --release -p slm-cli -- chat model.gguf --system "Answer briefly." --prompt "What is 2 + 2?"
cargo run --release -p slm-cli -- generate model.gguf --prompt "The capital of France is"
```

`slm chat` renders the GGUF's `tokenizer.chat_template` for one turn. Use `--enable-thinking` or `--enable-thinking false` to override the template default. `slm generate` accepts raw text, including preformatted conversations.

## Cache

Q4 is the default for attention head widths divisible by 16. Each group of 16 keys or values uses 10 bytes. This can change token choices. For the F16 reference set `Config::kv_cache_dtype` to `Some(slm_engine::kernels::CacheFormat::F16)` or pass `--kv-cache-dtype f16`. Other head widths require F16. The GGUF weights and recurrent state keep their own formats.

For a second copy of long prefixes on a local SSD, set `Config::local_ssd` to a writable directory and a byte budget.

```rust
use slm_engine::{Config, LocalSsdConfig};

let config = Config {
    memory_limit_bytes: Some(1 << 30),
    local_ssd: Some(LocalSsdConfig {
        directory: "/mnt/ssd/slm".into(),
        capacity_bytes: 512 << 20,
    }),
    ..Config::default()
};
```

Each engine starts with an empty temporary file. A normal finish queues complete KV blocks and the latest complete recurrent checkpoint. Aborted requests skip saving. The store evicts idle blocks in least-recently-used order and falls back to computation on a read error.

The engine checks RAM first. It can restore a longer prefix from disk when the store has all its KV blocks and state fragments. The final prompt token runs again for logits. `RequestOutput::num_cached_tokens` counts the combined hit.

The active context must still fit in RAM. For Qwen3.5-0.8B at block size 16, the transfer buffers use 1.875 MiB in Q4 or 6 MiB in F16. See `AsyncLLM::memory().connector_bytes`. Allow room for the index and OS file cache.
