# slm-engine

CPU-only inference engine for small language models, written in Rust as a library. It is the replacement for the llama.cpp-based engine behind [slm_server](https://github.com/XyLearningProgramming/slm_server); the current Python server is its first user, and a Rust web server will later use the library directly.

## Design

| Area | Choice |
|---|---|
| Structure | Like vLLM v1: one step loop, a scheduler, a model runner and a block manager; one process, one copy of the model |
| Batching | Continuous batching on by default: a new request joins the running step. Prefix caching, batching and streaming each have a setting |
| Workload | Small batches (under 4) and long multi-turn requests with tool calls; time per token and time to first token for one request matter more than aggregate throughput |
| CPU | Multi-threaded with a configurable thread count (defaults to the CPUs given to the process); the same result for any count |
| Kernels | Scalar and 256-bit AVX2 with FMA; no AVX-512 code, since the target pod does not expose it |
| Attention cache | 4 bits per value by default, 16-bit as a setting: Qwen3-0.6B drops from 224 MiB to about 63 MiB at 2,048 tokens. Answers with the 4-bit cache are compared with 16-bit on a fixed prompt set before 4-bit becomes the default |
| Interface | Library only, plus a small command-line tool for tests; no HTTP server |
| Metrics | Same names, labels, types and meanings as vLLM v1 for shared features; the embedding app serves them at `/metrics` |
| Logs | No per-request or per-step lines by default; a debug setting adds one line per step with the time of each part |
| Memory | At or below the current engine's use, under the 1 GiB pod limit; few dependencies |
| Speed target | Within 20% of llama.cpp's generation speed, with the same temperature-0 answers on a fixed prompt set (same model file, hardware and cache storage) |

## Target environment

Measured on the production node:

| Item | Value |
|---|---|
| CPU | AMD EPYC-Genoa, 3 cores on the node, 2 allocated to the pod |
| Instructions | `avx2` and `fma` present; `avx_vnni`, `avx512f`, `avx512_vnni` absent |
| Memory | 1 GiB pod limit; memory is the bottleneck, not compute |
| Baseline | llama.cpp on Qwen3-0.6B Q4_K_M (484 MB): about 34 tokens/s reading a prompt, 6.6 to 7.6 tokens/s generating, 36 to 37 s to first token on a ~1,260-token prompt |
| Shared prefix | First token after 2.1 s when a follow-up turn reuses the earlier prompt |

## Models

- Qwen3-0.6B (484 MB, 4-bit) first, checked against llama.cpp.
- Qwen3.5-0.8B (532 MB, `Q4_K_M`) next, before any other model work. Its 16-bit cache needs about 24 MiB at the target context, plus 18 MiB of state per request.
- No other model families.

## Out of scope

- A web server inside the engine
- GPUs, tensor or pipeline parallelism
- Other model families
- Image input
- Serving many users at once

## Status

Design. No implementation yet.
