# slm-engine

CPU-only Rust inference library for small language models, structured like vLLM v1 and targeting llama.cpp speed on Qwen3.5-0.8B first, followed by Qwen3-0.6B within a 1 GiB pod.

- **Requirements**: vLLM v1 engine (step loop, scheduler, model runner, block manager), continuous batching on by default, prefix caching, streaming, multi-threading, library only, vLLM-compatible metrics, 4-bit attention cache by default.
- **CPU**: AMD EPYC-Genoa, 2 cores in the pod, 256-bit AVX2 + FMA; no AVX-512 or VNNI.
- **Details**: see [AGENTS.md](AGENTS.md).
