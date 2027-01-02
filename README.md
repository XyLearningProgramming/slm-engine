# slm-engine

**Aim** · CPU-only Rust inference · Small language models · 2 cores · 1 GiB

**[Performance](benchmark/)** · Qwen3.5-0.8B · i7-11700K AVX2 · 20.9 tokens/s · 1,058-token prompt · First token in 13.67 s cold (2× llama.cpp) or 0.50 s with 1,024 cached

**[Memory](benchmark/#memory)** · 957 MiB peak under 1 GiB · Mapped GGUF · KV and recurrent state · Activations and runtime

**[Features](docs/usage.md)** · GGUF · Continuous batching · Streaming · Prefix reuse · Q4/F16 KV cache · SSD offload · Prometheus

Deployment target · [x3huang.dev](https://x3huang.dev)
