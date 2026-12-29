# AGENTS.md

Detailed requirements and limits for `slm-engine`, a CPU-only inference engine library in Rust for small language models.

It replaces the llama.cpp-based engine behind [slm_server](https://github.com/XyLearningProgramming/slm_server). Like nano-vllm, it is a library only, without a web server. The current Python server is its first user; chatty is later rewritten as a Rust web server that uses the library directly.

Sources: [slm-server#19](https://github.com/XyLearningProgramming/slm-server/issues/19) (CPU facts), [slm-server#20](https://github.com/XyLearningProgramming/slm-server/issues/20) (requirements and limits), [slm-server#22](https://github.com/XyLearningProgramming/slm-server/issues/22) (performance baseline).

## Repository layout

Two packages in one workspace: the library `slm-engine` at the root and the command-line tool `slm-cli` in `slm-cli/`. The library stays dependency-light; `clap` is used by `slm-cli` only.

```
slm-engine/
├── Cargo.toml
├── Cargo.lock
├── rust-toolchain.toml
├── .github/workflows/ci.yml
├── README.md
├── AGENTS.md
├── LICENSE
├── src/
│   ├── lib.rs                  # public API re-exports only
│   ├── error.rs                # Error, Result
│   ├── config.rs               # Config (client settings), EngineConfig, CacheConfig, SchedulerConfig
│   ├── sampling.rs             # SamplingParams, Rng
│   ├── engine.rs               # module declarations and re-exports
│   ├── engine/
│   │   ├── core.rs             # EngineCore: scheduler side; in process or on its own thread with steps scheduled ahead
│   │   ├── async_llm.rs        # AsyncLLM: the front end over the engine core's thread
│   │   ├── output_processor.rs # step outputs to request outputs; the per-request collector
│   │   ├── sequence.rs         # Sequence, SequenceStatus
│   │   ├── scheduler.rs        # step budget, arrival order, prompt chunks, preemption
│   │   ├── block_pool.rs      # the block pool: free queue in release order, cached block hashes
│   │   ├── kv_bytes.rs         # the cache bytes the model runner owns; state pieces in a block
│   │   ├── coordinator.rs      # the cache policy over the pool, one manager per cache kind
│   │   ├── coordinator/        # full attention (key/value blocks by hash), recurrent state (two pages, boundaries)
│   │   ├── kv_cache_manager.rs # KVCacheManager: the layout-free interface the scheduler calls
│   │   ├── kv_connector.rs     # the connector's two halves, the registry, the no-op connector
│   │   ├── kv_connector/       # memory_store: a store in this process, the shape of a store on disk
│   │   ├── model_runner.rs     # ModelRunner on the executor thread: one model copy, Batch, execute and sample
│   │   └── context.rs          # ForwardContext
│   ├── layers.rs
│   ├── layers/
│   │   ├── attention.rs        # gated attention over the key/value blocks
│   │   ├── delta_net.rs        # linear attention with per-request state
│   │   ├── activation.rs
│   │   ├── embed_head.rs
│   │   ├── layernorm.rs
│   │   ├── linear.rs
│   │   ├── rotary_embedding.rs
│   │   └── sampler.rs
│   ├── models.rs              # Model trait and registry
│   ├── models/
│   │   └── qwen35.rs           # qwen3.rs next
│   ├── kernels.rs              # module declarations and re-exports
│   ├── kernels/
│   │   ├── threads.rs          # thread count and splitting an operation into pieces
│   │   ├── scalar.rs           # reference implementation
│   │   ├── scalar/             # one file per kernel
│   │   ├── cache.rs            # cache format and key/value block layout, shared by every backend
│   │   └── avx2.rs             # 256-bit AVX2 + FMA
│   ├── gguf.rs                 # GGUF metadata and tensor headers
│   ├── hub.rs                  # Hugging Face cache and download
│   ├── tokenizer.rs            # Tokenizer from GGUF metadata
│   ├── weights.rs              # memory-mapped tensors
│   └── metrics.rs              # vLLM v1 metric names, labels, types
├── slm-cli/
│   ├── Cargo.toml
│   └── src/main.rs            # test CLI: generate / bench
├── tests/
│   ├── common/                # helpers shared by the integration tests
│   ├── fixtures/
│   ├── batching.rs            # chunked and mixed steps equal one-token steps
│   ├── engine.rs              # requests share steps and match running alone
│   └── scheduler.rs
└── benches/
    └── generation.rs
```

Layout rules:
- Rust 2024 edition; `rustfmt` defaults; `clippy -D warnings`.
- Modules use `name.rs` + `name/` (no `mod.rs`).
- Constructors follow the Rust API guidelines: `new` takes configuration arguments; `from_gguf` builds a value from a parsed `Gguf`; `Gguf::open` is the only function that opens a file.
- `lib.rs` holds only re-exports; implementation lives in the named modules.
- `AsyncLLM` is the single public entry type, named and shaped as vLLM v1's front end; the engine core (`EngineCore`) is public beside it for a caller that wants to run the core loop itself.
- `kernels` picks scalar or AVX2+FMA at runtime; scalar is the reference path. No global `target-cpu=native` or AVX2 compile flags.
- Dot products follow llama.cpp's CPU path: the activations are rounded to 8-bit integers per 256 values and multiplied with integer arithmetic; the attention key/value cache is 16-bit by default.
- A weight format is chosen once per operation from `Quant`, and each format is one type behind two kernel traits: `RowDot` (block bytes, activation rounding, row dot) drives `matmul` and `Dequantize` (block sizes, dequantization) drives `dequantize`, each through one generic driver. The block sizes come from `Quant`.
- `tokenizer` builds a byte-level BPE tokenizer from the GGUF file's tokenizer metadata and the splitting rule named in `tokenizer.ggml.pre`, which `tokenizer.rs` keeps a table of: `Tokenizer::from_gguf(gguf)`, `encode`, `decode`. Chat templates are rendered by the caller.
- The weights stay in one read-only memory map and are never copied; the `Gguf` header is read only while loading and is dropped once the model and tokenizer are built, since it holds the tokenizer strings (32 MiB for Qwen3.5-0.8B, measured 2026-12-29). The map is opened a second time by `Weights` and shared by every tensor, so the header's own mapping can go.
- Domain cleanliness: a module holds only what belongs to its own area, and a generic module carries no knowledge of a specific model. Example: the Qwen3.5 model and the default model file live in `models/qwen35.rs`; `hub.rs` only downloads and caches, and `tokenizer.rs` builds a tokenizer from the GGUF metadata and the splitting rule it keeps under the name used in `tokenizer.ggml.pre`.
- `metrics` defines and records metrics only; no HTTP endpoint.
- `#![deny(unsafe_code)]` stays at the crate root; only the `weights` and `kernels` modules allow unsafe code, locally.
- `models::Model` is a trait (`info`, `cache_specs`, `forward`) that a model file implements. `ModelConfig` is a model's own config, one variant per architecture, and `ModelConfig::from_gguf` reads the config of the model that the file's `general.architecture` names; a caller may also change or build a config by hand. `models::from_config(config, weights)` builds the model from its config and the weights and returns it as `Box<dyn Model>`, as vLLM's registry returns one model object: it hands the config and the weights to the model's constructor (`Qwen35::new(config, weights)`), and the model never reads the file. A model is its config, its layers and a forward over one step; it holds no tokenizer and owns no cache. `Config` holds engine settings only; a model's own config comes from its GGUF file.
- `Model::forward` runs one step: the tokens of several sequences, grouped by sequence in a `ForwardContext` (`tokens`, `positions`, per-sequence `queries`, `seq_lens`, `block_tables`, `state_blocks`, and `logits_indices`). Every projection takes a token count (`matmul(out, x, tokens, weight)`), so each weight row is read once per step; attention and the delta state move forward one sequence at a time. Logits are computed only for `logits_indices`. Each token's arithmetic is the same as in a one-token step, so a result does not depend on how tokens are grouped into steps.
- The key/value cache is paged: one block table per sequence, and one block id standing for a block in every attention layer; a block holds `block_size` tokens of key/value rows (16 by default, as in vLLM v1). The cache holds bytes in a cache format (`kernels::CacheFormat`, 16-bit only for now); the kernels pack and read it and nothing else knows the layout, as with `Quant` for weights. A model declares what its layers need through `CacheSpec`: `FullAttention` for paged key/value blocks and `RecurrentState` for the state of a group of delta layers. Qwen3.5 declares one state group per delta layer.
- A pool block is one key/value page wide, and every group reads its own pages in the same bytes of a block: the first half of the pool holds every block's key pages and the second half every block's value pages, and a state page reads its pieces from both halves. A delta layer's state is larger than a block, so a state page spans six blocks for Qwen3.5 (1,122,304 bytes of state in 196,608-byte blocks), which need not be adjacent; the layer reads its state through pieces that may run from one block into the next. A sequence holds two live state pages per group and each step reads one and writes the other, so the state from before a step is never overwritten; a page is zeroed when it is handed out.
- The cache has the parts of vLLM v1, each in its own file. `BlockPool` (`engine/block_pool.rs`) is the pool of equally sized blocks: how many sequences hold each block, the free queue in release order (the least recently used first, as vLLM v1's `FreeKVCacheBlockQueue`), and the dictionary of key/value blocks kept under their hashes. `KVBytes` (`engine/kv_bytes.rs`) holds the bytes and belongs to the model runner alone; nothing else reads or writes the cache. The policy over the pool is one manager per kind of cache group, as vLLM v1's `SingleTypeKVCacheManager`s: `FullAttentionManager` (`coordinator/full_attention.rs`) grows a sequence's key/value table and keeps full blocks reusable by hash; `RecurrentStateManager` (`coordinator/recurrent_state.rs`) hands out two state pages per sequence, keeps the pages written at a block boundary under the boundary's hash, and swaps a kept page before a later step would write it. `Coordinator` (`engine/coordinator.rs`) holds the pool, the managers and the state groups, and `KVCacheManager` (`engine/kv_cache_manager.rs`) is what the scheduler calls: `get_computed_blocks`, which restores the longest prefix for which the cache holds both the key/value blocks and the state pages of every group at that boundary, never covering the request's last token, which is read again for its logits, `allocate_slots`, `allocate_states`, `ensure_writable`, `complete`, `free` and `free_sequence`. The scheduler knows no hash, checkpoint or page: `KVCacheManager` and the `Scheduler` never see bytes or layers. Where vLLM v1 grows the key/value page until it matches a state page (1,680 tokens for this model), here the key/value setting sets the block and a state page spans several blocks.
- The prefix cache works as in vLLM v1. Each full block of a sequence's tokens is hashed together with the hash of the blocks before it (`hash_block_tokens`), so a chain of hashes names a prefix. After a step, the sequence's full key/value blocks are kept under their hashes and stay reusable after the sequence releases them; a new block takes the least recently released one. A waiting sequence is admitted from the cache where a block boundary has both the key/value blocks of its prefix and the kept state pages for that boundary, which it then holds like its own pages: it starts with that many tokens read. A step that ends at a block boundary keeps the state pages it wrote, under the same hash as the key/value blocks; a sequence keeps one boundary at a time, and the oldest kept boundary is dropped when the pool has no free block. A prompt is read in chunks that end at block boundaries, so the state at each boundary exists. Key/value blocks alone cannot be reused without the state, since the delta layers need the state at the boundary.
- `Config` holds only what the client sets, each field optional, as vLLM v1's engine arguments do. `Config::resolve` reconciles it with the model's `ModelInfo` into an `EngineConfig`: a `CacheConfig` (`bytes_per_block`, `block_size` in tokens of key/value rows, `kv_cache_dtype`, `num_blocks`, `enable_prefix_caching`) and a `SchedulerConfig` (`max_model_len`, `max_num_batched_tokens`, `max_num_seqs`, `long_prefill_token_threshold`), named as in vLLM v1. `max_model_len` defaults to the model's context length and cannot exceed it. The pool is sized from the memory limit (the cgroup's, or `memory_limit_bytes`) times `memory_utilization` (0.9 by default): what is left after the model weights, the logits rows, a 64 MiB runtime allowance and the step buffers goes to the pool, as whole blocks. The step budget defaults to as many tokens as fit in an eighth of the memory left after the model, and never less than `max_num_seqs`. The pool must hold at least three state pages per group and one key/value block for each of `max_num_seqs` sequences, else the settings are refused.
- `Scheduler::schedule` follows vLLM v1. Running sequences come first in arrival order, each reading its remaining prompt or one new token within `max_num_batched_tokens`; a prompt still being read takes at most `long_prefill_token_threshold` (8) tokens in a step shared with other sequences, and any number when alone. Waiting sequences are admitted in arrival order while `max_num_seqs` allows and the whole prompt fits in free key/value blocks. A waiting sequence is admitted only if the pool can hold its whole prompt, which it then reserves. When a running sequence cannot get a block, the newest running sequence is preempted, as in vLLM v1: its blocks are freed and it returns to the head of the waiting queue to be computed again. `EngineCore::step` fails when a request can never be scheduled, which means it needs more blocks than the pool holds; the front end reports that failure on every request in flight.
- The engine has the parts of vLLM v1, each on its own thread where vLLM has one. `EngineCore` (`engine/core.rs`) owns the scheduler, the sequences and the cache manager's metadata; `EngineCore::new` runs it in process, where `step` runs each batch on the calling thread, and `EngineCore::start` runs it on its own thread and returns `EngineCoreClient`, the queue of its outputs and its thread. Requests and aborts reach the core as `EngineCoreMessage` on its input queue from any thread. The executor thread, as vLLM's worker, owns the `ModelRunner` and so the model and the cache bytes: the core hands it a `Batch` (the step's tokens grouped by sequence, the block tables, the state pages of each step and how each row is sampled) over the batch queue, and the executor runs the model and samples each row, so logits never cross between threads; `Drop` of the core closes the queue and joins the executor.
- With the executor, the core schedules ahead as vLLM v1's async scheduling does: `step_with_batch_queue` prepares the next step while the model runs the one before it, with at most two batches in flight (`MAX_CONCURRENT_BATCHES`, vLLM's default `max_concurrent_batches`). A decoding sequence gets one token per step scheduled, the token the step before it samples, carried as a placeholder (`model_runner::PLACEHOLDER`) that the runner fills from that step's sample before the model reads it. A sequence never has a step past its length, at most two steps in flight, and while a batch is in flight the scheduler takes no blocks from another sequence (a step's blocks cannot be freed under the model) and releases a finished sequence's blocks only once no step in flight reads them; a step scheduled for a sequence that the step before ended is dropped by the runner. Each step of a sequence alternates between its two state pages by the sequence's step number, so a step prepared ahead already knows its pages and a page kept at a block boundary is swapped for a fresh one before a later step would write it.
- The model's operations are split over threads inside the executor, as a worker's operator library splits one operation: `Config::num_threads` (default the CPU quota of the cgroup, else the CPUs available, as vLLM sizes its worker pool from the machine) sets the count in `kernels::threads`, and `matmul` splits output rows and `attention` splits query heads, each piece computed whole on one thread with its own span of the output, so every thread count gives the same logits (checked by test). Tuning the splits is Phase 5.
- A KV connector moves cache blocks between the pool and a store outside the engine, as vLLM v1's `KVConnectorBase_V1` does through its scheduler and worker roles, and the local cache is never a connector: it is the pool and the coordinators every request goes through, and a connector is a second store reached through them. `engine/kv_connector.rs` defines the two halves. `SchedulerConnector` runs on the engine core's thread: `get_num_new_matched_tokens` says how many tokens of a request the store holds, a prefix of whole blocks that never covers the last token, or that the request's own tokens are still being stored, in which case the request waits for the batch that stores them; the scheduler then gives the request local blocks for them (`admit_from_connector`), which count as read, and `schedule_load` names the blocks the executor fills; `request_finished` hands over a finished request's full key/value blocks and the state it kept at its last block boundary and returns whether the connector takes them, in which case the pool holds them until `saves_done`; `build_connector_meta` yields the work for the next batch. `WorkerConnector` runs on the executor's thread beside the cache bytes: `bind_connector_meta`, `start_load_kv` fills the pool's blocks from the store before the model reads them, and `wait_for_save` stores the finished requests' blocks after the model wrote them. Both halves finish before they return: a load is complete when the model runs and a save when the next batch ends, and a pending save with nothing else to run goes out in an empty batch. Every pool block has the same bytes whatever group reads it, so a connector moves whole blocks by `block_id` and hash (`BlockRef { block_id, hash, kind }`, the kind being a key/value block or the state of one recurrent group) without knowing layers or layout; the state at a boundary is stored under the same hash as the key/value block of that boundary. `Config::kv_connector` names a connector in the registry `kv_connector::register` fills (`memory_store` is built in: a store in this process's memory, the shape of a store on a local drive); none means the no-op connector. A finished step keeps its boundary state for a connector to store even where the local prefix cache is off.
- `AsyncLLM` (`engine/async_llm.rs`) is the front end, as vLLM's `AsyncLLM`, and `step` belongs to the engine core alone: it owns the tokenizer, the `OutputProcessor` and the engine core's client. `add_request` tokenizes, registers the request with a `RequestOutputCollector` and queues it on the core, returning the collector; `generate` streams the collector's outputs as vLLM's `generate` reads its collector, taking what is waiting or waiting for the core's next output; `generate_all` returns the final output; `get` reads a collector's next output; `process_outputs` turns what the core has produced into request outputs without waiting; `abort` takes requests out, ending each reader with an abort output; dropping the `AsyncLLM` closes the core's queue and waits for its last request. `OutputProcessor::process_outputs` turns step outputs into `RequestOutput { request_id, prompt_token_ids, outputs: [CompletionOutput { index, text, token_ids, finish_reason, stop_reason }], finished, num_cached_tokens }`, decoding new tokens as they arrive like vLLM's `IncrementalDetokenizer`, and is the only loop over a step's outputs. `SamplingParams::output_kind` chooses what an output holds: cumulative tokens (default), the delta since the output before, or only the final output. Stop conditions follow vLLM: `SamplingParams::stop` holds strings that end the request once its text contains one, with the text cut before the string unless `include_stop_str_in_output` is set and the tokens past it dropped; `stop_token_ids` holds token ids that end the request when sampled; `CompletionOutput::stop_reason` names what stopped it.
- A model owns its view of the weights: a `Tensor` shares the file's memory map and carries its own range, so `Model` has no lifetime and is `Send`, and the model moves into the engine core's thread. The map is never copied.
- `kernels::attention` is one function for decoding and prompt reading. It takes a sequence's chunk of query tokens, its key/value blocks and its length; query token `i` of the chunk attends to positions `0..=seq_len - q_len + i`. The KV connector reaches the cache through the block bytes, not through this kernel.
- `kernels/scalar/` holds one file per kernel (`matmul`, `attention`, `dequantize`, `norm`, `activation`), plus `formats.rs` for the weight formats two kernels read and `fixtures.rs` for test blocks they share. `kernels/cache.rs` holds the cache format and the key/value block layout that every backend shares. Module root files such as `kernels.rs` and `kernels/scalar.rs` hold only module declarations and re-exports.
- Unit tests are colocated; integration tests live in `tests/`; short speed checks in `benches/` and `slm-cli`. A part that does not depend on the model's output is tested without the model: `tests/connector.rs` runs the engine core in process over a mock model whose forward writes each token into the cache blocks it touches, so the cache and the KV connector are checked in milliseconds.

## Working process

- Build one phase at a time, in the order below. A phase starts with a short design discussion about interfaces and abstractions, then implementation, then its gate must pass before the next phase starts.
- vLLM v1 source is the reference for every shared mechanism: step loop, scheduler, block manager, prefix cache and metrics. Read it before designing; record where this engine differs and why.
- Interfaces change when a later phase needs it; each change is discussed first.
- Idiomatic Rust only. Few comments: the code reads by itself, as in vLLM and nano-vllm; a comment only where the code cannot say why. Command-line output is one short line per result.
- The owner reviews every change before it is pushed; no push to `main` without explicit confirmation. Local commits are fine.
- Decisions made during a phase are recorded in that phase's row.

## Testing

| Where | Runs |
|---|---|
| Mac (arm64), `cargo test` | Scalar path; AVX2 tests skip when the CPU lacks AVX2 |
| Mac, `cargo check --target x86_64-unknown-linux-gnu` | AVX2 code compiles |
| CI, x86_64 Ubuntu | Full tests in release mode; AVX2 tests run when the runner has AVX2 with FMA. Downloaded crates and compiled dependencies are cached between runs (`Swatinem/rust-cache`, keyed by the lock file and toolchain) |
| Mac, x86_64 Linux container (`docker run --platform linux/amd64`) | AVX2 runs: AVX2 and FMA are present and execute (C probe, 2026-12-28); the Rust build for this container is set up in Phase 5 |
| Generation parity | 8 prompts, 32 tokens each, from llama.cpp's server at temperature 0 (`tests/fixtures/generation_qwen35.json`, reference image recorded there; `cargo test --release`). The engine is fed llama.cpp's tokens and compared at each of the 256 steps: (1) wherever llama.cpp's top two candidates are 0.3 or more apart, the same top token; (2) the log-probability of llama.cpp's top token differs by a median of at most 0.05 and never by more than 1.0. Whole sequences are not compared: rounding matrix inputs to 8 bits makes any two implementations differ at close calls, llama.cpp's own builds included (3 to 5 of 8 sequences equal between any two; the largest gap at a differing choice was 0.217). Measured 2026-12-28 (scalar, Mac): 234 of 234 clear steps equal, 250 of 256 steps overall, median drift 0.009, largest 0.36 |
| Model file | A local GGUF path is used as it is. `owner/repo:file.gguf` (the current `main`) or `owner/repo@commit:file.gguf` is downloaded once into the Hugging Face cache and reused after that, as vLLM does. The cache folder is `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`; the endpoint is `HF_ENDPOINT`, else `https://huggingface.co`. Tests use `models::qwen35::MODEL_QWEN3_5_0_8B`, which is pinned to one commit. CI restores the cache folder under a fixed key |

- Speed numbers come from short runs on the target node only; CI and local runs check correctness.

## Phases

| # | Builds | Gate | Status | Decisions |
|---|---|---|---|---|
| 0 | Cargo skeleton, CI, local AVX2 probe | CI green on Ubuntu; local `cargo test` passes | done 2026-12-28 | The kernel selection is made inside the kernels module at runtime and is added together with the kernels in Phase 2 |
| 1 | GGUF reader, tokenizer, Qwen3.5 model config, model lookup | Tokenizer matches llama.cpp on fixed prompts with Qwen3.5-0.8B | done 2026-12-28 | The first model is Qwen3.5-0.8B. A model is a local GGUF path or `owner/repo@commit:file.gguf` on Hugging Face, downloaded once into the Hugging Face cache and reused, as vLLM does. The text-splitting rule before BPE and the default model file live in `models/qwen35.rs`; the rule is kept under the name in `tokenizer.ggml.pre` (only `qwen35`), as llama.cpp does, because the GGUF stores the name and not the rule. Changed 2026-12-29: the model no longer builds the tokenizer, and the rule table lives in `tokenizer.rs` |
| 2 | Scalar Qwen3.5 forward: weights, layers, kernels, model registry, greedy sampler, CLI | Same next token as llama.cpp wherever its top two candidates are 0.3 or more apart, with the drift limits under Testing; memory measured | done 2026-12-28 | Weights stay quantized in a memory map and are converted block by block during each multiply. Sampling is per request (`SamplingParams`, temperature default 1.0, as in vLLM); this phase builds greedy sampling only. The cache precision is an option; this phase builds one precision only. Each not-yet-built option carries a `TODO` naming the phase that builds it (temperature above 0: Phase 3; 4-bit cache: Phase 5). Generation is streamed as an iterator and also available as a collected result. The attention key/value cache is 16-bit by default, as llama.cpp's is; other precisions are Phase 5 options. Dot products use llama.cpp's integer path. The parity set is 8 prompts of 32 tokens from llama.cpp's server at temperature 0. The test command has vLLM's command-line shape: a command, the model as a positional argument, then long options (`slm generate <model> --prompt <text> --max-tokens <n>`). The query is rounded to 16-bit in attention, as in llama.cpp's default attention path. Measured on the Mac in release mode with one thread: 2.2 tokens/s and 670 MB peak resident memory for 16 tokens. Changed 2026-12-28: the command-line tool is its own package `slm-cli` in the workspace and parses arguments with `clap`; it moves to `Engine` in Phase 3 |
| 3 | Engine core: scheduler, block manager, prefix cache, continuous batching, streaming | Scheduling and cache tests; same result for any thread count | built 2026-12-29 | The model trait and registry, `Config` with client settings reconciled with the model and the memory limit, one cache pool of key/value-sized blocks, state pages across blocks, the scheduler as in vLLM v1 (arrival order, step budget, prompt chunks ending at block boundaries, preemption of the newest sequence), the prefix cache with chained block hashes and kept state at block boundaries, `AsyncLLM` over an `EngineCore` on its own thread with an input queue and a blocking wait when idle, an executor thread that owns the model and the cache bytes, steps scheduled ahead with placeholder tokens and at most two batches in flight, operator threads over `Config::num_threads`, `AsyncLLM::memory` reporting the model, cache and step bytes, the cache split into the block pool, the cache bytes, one coordinator per cache kind and the `KVCacheManager`, and the KV connector seam (`SchedulerConnector` and `WorkerConnector`, a registry by name, the no-op connector and the in-memory `memory_store`), `add_request` returning a per-request collector, streaming `generate` and `generate_all`, stop strings and stop token ids, and temperature sampling with an optional per-request seed. Tests: scheduler and cache unit tests, a chunked or mixed step equals one-token steps, a follow-up turn reuses its earlier tokens and matches computing them again, two requests together match running alone, and the generation parity is unchanged: 234 of 234 clear steps, 250 of 256 overall, median drift 0.009, largest 0.36. Not built: a connector for a store outside the process (the seam and the in-memory store are the shape), and metrics (Phase 4) |
| 4 | Metrics and log settings | Metric names and labels match the vLLM v1 list; no request or step logs by default | pending | |
| 5 | Speed: AVX2 kernels, threading, 4-bit KV cache | Within 20% of llama.cpp generation speed on the node; 4-bit and 16-bit answers compared | pending | Iterate on the Mac container first, then benchmark on the node. The attention kernel takes the key/value cache and its length, so one function serves both prompt reading and generation. Built in Phase 3: the cache format (16-bit only) and the single attention kernel; the 4-bit format and the AVX2 versions plug into them |
| 6 | Python binding for slm_server and release pipeline | slm_server runs on the engine; the crate release is published | pending | The release credential stays outside the repository; how it reaches CI is decided in this phase |
| 7 | Qwen3-0.6B | Compared against llama.cpp | pending | |

## Requirements

Model order, changed 2026-12-28: Qwen3.5-0.8B comes first, then Qwen3-0.6B. Requirement 8 and limit 3 below keep the order written in slm-server#20 until that issue is updated.

Requirement 3, changed 2026-12-28: prefix caching and batching are always on and have no switch, as in vLLM v1.

| # | Requirement | How we check it |
|---|---|---|
| 1 | Comparable performance | Within 20% of llama.cpp's generation speed, and the same answers at temperature 0 on a fixed prompt set. Both sides use the same model file, hardware and cache storage |
| 2 | Structure like vLLM v1 | One step loop, a scheduler, a model runner and a block manager; one process with one copy of the model |
| 3 | Prefix caching, batching and streaming can be switched on; continuous batching is on by default | Each has a setting. With default settings, a new request joins the running step, and a follow-up turn skips the tokens it has already read |
| 4 | CPU only, can use several cores | Thread count is a setting, or defaults to the CPU amount given to the process; the result is the same for any count |
| 5 | Speed per request matters more than throughput | Small batches (under 4) and long requests with many turns and tool calls; judged by time per token and time to first token for one request |
| 6 | Library only, no web server | Library plus a small command-line tool for tests. Any HTTP API lives in the application that uses it. The current Python server is its first user; chatty is later rewritten as a Rust web server that uses the library directly |
| 7 | Observability like vLLM v1: metrics, almost no logs | For every shared feature, report the matching statistics from vLLM's [metrics list](https://docs.vllm.ai/en/latest/usage/metrics/), keeping vLLM v1's names, labels, types and meanings so vLLM dashboards and alerts work unchanged. Covers tokens read, generated and reused from cache, cache hit rate, running/waiting requests, cache fullness, and per request: waiting time, prompt read time, generating time, time to first token and time per token. The metric list is defined inside the engine; the consuming app serves it at `/metrics`. By default no log line per request or step. A debug setting adds one line per step with the time of each part |
| 8 | Qwen3-0.6B first, then Qwen3.5-0.8B | Run the model file now in production (Qwen3-0.6B) first and check it against llama.cpp. Add Qwen3.5-0.8B next, before any other model work |
| 9 | Memory saved by a 4-bit cache and Qwen3.5-0.8B | Attention cache stored at 4 bits per value by default; 16-bit remains a setting. For Qwen3-0.6B this lowers the cache from 224 MiB to about 63 MiB at 2,048 tokens. Qwen3.5-0.8B needs about 24 MiB at 16-bit, plus 18 MiB of state per request. Compare 4-bit and 16-bit answers on a fixed prompt set before 4-bit becomes the default |

## Limits

| # | Limit | Today's value |
|---|---|---|
| 1 | Minimal memory footprint | At or below today's use, under the pod limit of 1 GiB. Few dependencies; written in Rust. Planned savings: 4-bit cache and Qwen3.5-0.8B |
| 2 | Limited CPU cores | 3 cores on the node, 2 for the pod. The pod sees 256-bit AVX2 and FMA only. Sustained CPU use is limited by the hosting plan, so speed tests stay short |
| 3 | Model support | Qwen3-0.6B first (the 484 MB file now in production), then Qwen3.5-0.8B (the 532 MB `Q4_K_M` file). No other model families |

## Target node and CPU

Recorded read-only inside the running model server pod on 2026-12-25.

| Item | Value |
|---|---|
| CPU model | AMD EPYC-Genoa Processor |
| Cores on the node | 3 |
| Cores in the pod | 2 |
| `avx2` | Present |
| `fma` | Present |
| `avx_vnni` | Absent |
| `avx512f` | Absent |
| `avx512_vnni` | Absent |

- The processor family supports 512-bit instructions, but the virtual machine does not expose them to the pod. Plan a plain version and a 256-bit AVX2 version; no 512-bit version is needed.
- The other node of the cluster reports no CPU model through node status. The model server does not run there.

## Performance baseline

Measured on 2026-12-25 on the production server with llama.cpp and the production model.

| Item | Value |
|---|---|
| Model file | Qwen3-0.6B, 484 MB, 4-bit (the file in production) |
| Production server | llama.cpp through the Python server, defaults: 2 threads, context 2,048 tokens, batch 512 tokens |
| Second-server tests | llama.cpp's own server, pod limits (2 cores, 1 GiB) |
| Prompt | One sentence repeated 60 times, about 1,260 tokens |
| Answer length | Cut at 96 tokens (production) or 128 tokens (second server) |

### Production server, in place

Four normal chat requests, sent one at a time.

| Request | Shares its start with the request before | First token after (s) | Tokens generated | Generating speed (tokens/s) | Time per token (ms) | Whole request (s) |
|---|---|---|---|---|---|---|
| R1 | No, first request | 37.2 | 96 | 6.6 | 152 | 51.7 |
| R2 | Yes, the long message | 2.1 | 96 | 7.3 | 136 | 15.0 |
| R3 | No, different text of same length | 37.3 | 96 | 7.6 | 131 | 49.7 |
| R4 | No, first request again | 36.5 | 96 | 7.6 | 132 | 49.0 |

- Reading a new ~1,260-token prompt takes 36 to 37 seconds (about 34 tokens/s).
- Generating runs at 6.6 to 7.6 tokens/s.
- A follow-up turn sharing the earlier prompt gets its first token after 2.1 seconds.

### Memory and node state

| Moment | Server's own data (MiB) | Model file pages held (MiB) | Resident (MiB) | Peak resident (MiB) | Node available (MiB) | Node file cache (MiB) |
|---|---|---|---|---|---|---|
| Before requests | 65 | 4 | 69 | 97 | 709 | 634 |
| After R1 | 612 | 157 | 769 | 905 | 336 | 377 |
| After R2 | 612 | 172 | 783 | 905 | 329 | 383 |
| After all requests | 613 | 156 | 769 | 905 | 302 | 333 |

- The server needs 612 MiB for its own data. The model file (484 MB) does not stay in node memory, so part of it is read from disk again for every generated token.
- R3 and R4 read 10.4 GB from disk to generate 192 tokens, about 54 MiB per generated token. The node has 545 MiB of swap; 210 to 272 MiB was in use.

### llama.cpp's own server beside the production server

Lower bounds only: the second server took 450 to 510 MiB the node did not have.

| Test | Threads | Result |
|---|---|---|
| One request, context 2,048 | 1 | Prompt 35.6 tokens/s; generating 4.5 tokens/s (221 ms/token) |
| One request, context 2,048 | 2 | Prompt 41.9 tokens/s; generating 4.0 tokens/s (248 ms/token) |
| Same prompt again | 1 | 1,260 tokens reused, 11 read again (1.7 s); 32 tokens at 5.2 tokens/s |
| Same prompt again | 2 | 1,260 tokens reused, 11 read again (1.7 s); 32 tokens at 4.1 tokens/s |
| Three requests at once, context 512 each | 1 | 4.8 / 5.0 / 5.0 tokens/s each, 12.4 tokens/s total; all finished in 15.5 s |
| Three requests at once, context 512 each | 2 | 5.7 / 6.1 / 6.1 tokens/s each, 14.3 tokens/s total; all finished in 13.4 s |

- A second thread improved prompt reading by less than a fifth and made generating slower.
- Three requests together produced about three times as many tokens per second, with each request keeping most of its speed.
- Peak memory: one request at a time 863 MiB (1 thread) / 833 MiB (2 threads); three at once 814 / 816 MiB.
- Model pages re-read from disk during the single-request test: 234 MiB (1 thread) / 195 MiB (2 threads).

## What the new engine can gain

- Less of its own memory: 4-bit cache of 63 MiB instead of 224 MiB, small work buffers, no Python runtime.
- The model file (484 MB) needs to stay in memory.
- Memory is the bottleneck, not compute. The speed gain is not measured yet.

## Out of scope

- A web server inside the engine
- GPUs, and tensor or pipeline parallelism
- Other model families
- Image input
- Serving many users at once
