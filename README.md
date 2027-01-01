# slm-engine

CPU-only Rust inference library for small language models, structured like vLLM v1 and targeting llama.cpp speed on Qwen3.5-0.8B first, followed by Qwen3-0.6B within a 1 GiB pod.

- **Requirements**: vLLM v1 engine (step loop, scheduler, model runner, block manager), continuous batching on by default, prefix caching, streaming, multi-threading, library only, vLLM-compatible metrics, 4-bit attention cache by default.
- **CPU**: AMD EPYC-Genoa, 2 cores in the pod, 256-bit AVX2 + FMA; no AVX-512 or VNNI.
- **Details**: see [AGENTS.md](AGENTS.md).

## Chat and raw prompts

`slm chat` formats a user message with the Jinja template stored in the GGUF's `tokenizer.chat_template`. It requests a new assistant turn. The pinned Qwen3.5-0.8B template defaults to thinking off. Use `--enable-thinking` or `--enable-thinking false` to override the template.

```sh
slm chat model.gguf --system "Answer briefly." --prompt "What is 2 + 2?"
slm chat model.gguf --prompt "What is 2 + 2?" --enable-thinking
slm generate model.gguf --prompt "The capital of France is"
```

Use `slm generate` for raw text and prompts that already have delimiters. Chat requires a compatible template. The CLI and benchmark adapter each handle their own formatting. Library callers prepare their prompts before calling `AsyncLLM`.

## Attention cache precision

Q4 is the default for Qwen3.5. Each group of 16 keys or values uses 10 bytes. This increases the number of tokens the cache pool can hold within the same memory budget. The model weights and recurrent state keep their own formats.

Q4 can change token choices. For the higher-precision reference, set `Config::kv_cache_dtype` to `Some(slm_engine::kernels::CacheFormat::F16)` or pass `--kv-cache-dtype f16` to `slm generate`. A custom model whose attention head width is not divisible by 16 defaults to F16 and rejects an explicit Q4 request.

## Local SSD prefix cache

For long conversations that lose their prefix under RAM pressure, set `Config::local_ssd` to keep a second copy on a local disk. The default engine does no disk offloading.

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

Pass this config to `AsyncLLM::new`. Choose an existing writable directory on an SSD. Each engine opens its own temporary file, capped at the requested number of bytes rounded down to whole blocks. Starting another engine starts with an empty cache. The file may be sparse, so the limit does not reserve physical space.

The engine checks RAM first. On a normal finish (length, EOS or stop token), it queues missing full blocks and the complete recurrent checkpoint at the last full boundary. Aborts, including front-end stop strings, skip saving. A checkpoint already reclaimed under pressure cannot be saved. A later turn can resume past the RAM hit if disk holds the remaining KV blocks and all state fragments at the boundary. The final prompt token always runs again for logits. `RequestOutput::num_cached_tokens` counts the combined hit.

Disk reads and writes run on separate threads. Once a forward drains, a save only holds the full KV blocks and checkpoint until staging completes. A load holds its reserved destinations until completion, even on abort. These holds can delay admission in a small pool. Unrelated requests can run while those transfers are in flight. The store evicts idle blocks in least recently used order, skips saves that cannot fit, and falls back to computation on read errors. Invalid settings or an unusable directory fail engine construction.

The disk tier cannot extend the context that fits in RAM. The engine reserves up to 16 transfer buffers per direction, targeting at most 4 MiB each way with room for at least one block. With Qwen3.5-0.8B at block size 16 the buffers take 1.875 MiB in Q4 or 6 MiB in F16, reported by `AsyncLLM::memory().connector_bytes`. Allow headroom for the index and the OS file cache. On a drive shared with model weights, measure time to first token and memory pressure before enabling it in production.
