# AGENTS.md

Requirements, limits and design of `slm-engine`, a CPU-only inference engine library in Rust for small language models.

It replaces the llama.cpp-based engine behind [slm_server](https://github.com/XyLearningProgramming/slm_server). Like nano-vllm, it is a library only, without a web server. The current Python server is its first user; chatty is later rewritten as a Rust web server that uses the library directly.

Sources: [slm-server#19](https://github.com/XyLearningProgramming/slm_server/issues/19) (CPU facts), [slm-server#20](https://github.com/XyLearningProgramming/slm_server/issues/20) (requirements and limits), [slm-server#22](https://github.com/XyLearningProgramming/slm_server/issues/22) (performance baseline).

## Repository layout

Two packages in one workspace: the library `slm-engine` at the root and the command-line tool `slm-cli` in `slm-cli/`. The library stays dependency-light; `clap` is used by `slm-cli` only.

```
slm-engine/
├── Cargo.toml, Cargo.lock, rust-toolchain.toml, README.md, AGENTS.md, LICENSE
├── .github/workflows/ci.yml
├── src/
│   ├── lib.rs                  # public API re-exports only
│   ├── logging.rs              # the log level, and a logger for command-line programs
│   ├── error.rs                # Error, Result
│   ├── config.rs               # Config (client settings), EngineConfig, CacheConfig, SchedulerConfig
│   ├── metrics.rs              # the stats structs, the StatLogger trait and the Prometheus text render
│   ├── metrics/
│   │   └── logging.rs         # LoggingStatLogger: the periodic summary line at debug level
│   ├── sampling.rs             # SamplingParams, Rng
│   ├── gguf.rs                 # GGUF metadata and tensor headers
│   ├── hub.rs                  # Hugging Face cache and download
│   ├── tokenizer.rs            # Tokenizer from GGUF metadata; the table of splitting rules
│   ├── chat.rs                 # optional ChatTemplate and ChatOptions for GGUF chat prompts
│   ├── weights.rs              # memory-mapped tensors, Quant
│   ├── models.rs               # Model trait, ModelConfig, from_config
│   ├── models/
│   │   └── qwen35.rs           # Qwen3.5: config, layers, forward; the default model file
│   ├── layers/                 # attention, delta_net, activation, embed_head, layernorm, linear, rotary_embedding, sampler
│   ├── kernels.rs              # module declarations and re-exports
│   ├── kernels/
│   │   ├── threads.rs          # the engine's thread pool: thread count and splitting an operation into pieces
│   │   ├── pieces.rs            # how many pieces a kernel asks for
│   │   ├── cache.rs            # cache format and key/value block layout, shared by every backend
│   │   ├── isa.rs              # the instruction set, found once: the scalar path, or AVX2 with FMA and F16C
│   │   ├── timing.rs           # the time each kernel family took, for the debug step line
│   │   ├── formats.rs          # the readers of the quantized block layouts; fixtures.rs holds test blocks
│   │   └── <op>.rs, <op>/      # one root per operation: its public function, timed; scalar.rs holds the reference kernel
│   ├── engine.rs               # module declarations and re-exports
│   └── engine/
│   │   ├── async_llm.rs            # AsyncLLM: the front end
│   │   ├── core.rs                 # EngineCore: the scheduler side, in process or on its own thread
│   │   ├── scheduler.rs            # step budget, arrival order, prompt chunks, preemption
│   │   ├── sequence.rs             # Sequence, SequenceStatus
│   │   ├── context.rs              # ForwardContext
│   │   ├── kv_cache_manager.rs     # KVCacheManager: what the scheduler calls
│   │   ├── kv_cache_coordinator.rs # module declarations and re-exports
│   │   ├── kv_cache_coordinator/   # spec: CacheSpec; coordinator: the policy over the pool and its tests; full_attention, recurrent_state: one manager per cache kind
│   │   ├── block_pool.rs           # the block pool: reference counts, the free queue, cached block hashes
│   │   ├── kv_bytes.rs             # the cache bytes, owned by the model runner
│   │   ├── kv_connector.rs         # module declarations and re-exports
│   │   ├── kv_connector/           # base: SchedulerConnector, WorkerConnector and the block types; registry: the name-to-factory table; noop: the connector that does nothing; memory_store: a store in this process; local_ssd: a bounded temporary file
│   │   ├── model_runner.rs         # ModelRunner on the executor thread: Batch, execute and sample
│   │   └── output_processor.rs     # step outputs to request outputs; the per-request collector
├── slm-cli/
│   └── src/main.rs             # slm generate for raw completion, slm chat for a user message
└── tests/
    ├── common/                 # helpers shared by the integration tests
    ├── fixtures/               # llama.cpp's tokens and answers, and its tokenizer output
    ├── generation.rs           # the next token matches llama.cpp's
    ├── chat.rs                 # rendered prompts and IDs match llama.cpp with thinking on and off
    ├── tokenizer.rs            # the tokenizer matches llama.cpp's
    ├── qwen35_config.rs        # the Qwen3.5 config read from the file
    ├── batching.rs             # chunked and mixed steps equal one-token steps
    ├── engine.rs               # requests share steps and match running alone
    ├── lifecycle.rs            # the request lifecycle over a mock model: early EOS, aborts in flight, dropped rows, seeded sampling, admission
    ├── metrics.rs              # the metrics and the step line over a mock model, without the real model
    ├── scheduler.rs            # the scheduler's unit rules
    ├── model.rs                # an unknown architecture is refused
    └── connector.rs            # the cache, the shared-prefix checkpoint and the KV connector over a mock model, without the real model
```

Conventions:
- Rust 2024 edition, `rustfmt` defaults, `clippy -D warnings`. A module is `name.rs` with a `name/` directory beside it (no `mod.rs`); module root files such as `kernels.rs` and `lib.rs` hold only declarations and re-exports.
- `new` takes configuration arguments; `from_gguf` builds a value from a parsed `Gguf`; `Gguf::open` is the only function that opens a file.
- `AsyncLLM` is the single public entry type, named and shaped as vLLM v1's front end; `EngineCore` is public beside it for a caller that runs the core loop itself. A mechanism shared with vLLM v1 keeps vLLM v1's names. A kernel takes its operation's name (`attention`, `kv_store`, `delta_net`) and names the vLLM op it mirrors in its doc comment; the implementation (scalar, AVX2) shows in the module, not in the name.
- A module holds only its own area, and a generic module knows no specific model: `hub.rs` only downloads and caches, and the Qwen3.5 model and its default file live in `models/qwen35.rs`.
- `#![deny(unsafe_code)]` stays at the crate root; only `weights` and `kernels` allow unsafe code, locally.
- No component reads an environment variable to decide what it does; a setting enters through `Config`. The Hugging Face cache folder and endpoint in `hub.rs` are the one exception, as they follow Hugging Face's own variables.
- Unit tests are colocated and integration tests live in `tests/`. What does not depend on the model's output is tested without the model: `tests/connector.rs` runs the core over a mock model in milliseconds.

## Design

### Models and weights
- `Model` (`info`, `cache_specs`, `forward`) is implemented by a model file; it never reads the file, holds no tokenizer and owns no cache. `ModelConfig` (one variant per architecture) comes from `ModelConfig::from_gguf`, the config named by `general.architecture`, or from the caller by hand; `models::from_config(config, weights)` returns `Box<dyn Model>` through `Qwen35::new(config, weights)`. A model declares its cache needs with `CacheSpec`: `FullAttention` or `RecurrentState`; Qwen3.5 declares one state group per delta layer.
- `forward` runs one step over a `ForwardContext` (`tokens`, `positions`, per-sequence `queries`, `seq_lens`, `block_tables`, `state_blocks`, `logits_indices`). Every projection takes a token count (`matmul(out, x, tokens, weight)`), so a weight row serves a tile of tokens at a time; every kernel takes the whole step: attention over all sequences in one call, the delta state one sequence at a time in token order; logits are computed only for `logits_indices`; a token's result never depends on how tokens are grouped into steps.
- The weights stay in one read-only memory map, never copied; a `Tensor` shares it with its own range, so `Model` is `Send` with no lifetime. The map is locked in memory when the system allows it, since every token reads the whole file and an evicted page is read from disk again; a refusal (a limit on locked memory) leaves the map as it is and is logged once. The `Gguf` header is dropped once the model and tokenizer are built (32 MiB of tokenizer strings for Qwen3.5-0.8B).

### Kernels
- `Quant` names a weight format and its block sizes; each format is one type behind `RowDot` (drives `matmul`) and `Dequantize` (drives `dequantize`). Dot products follow llama.cpp's CPU path: activations are rounded to 8-bit integers per 256 values and multiplied with integer arithmetic. The AVX2 dots follow llama.cpp's AVX2 kernels' lane structure and the scalar dots group their products into the same lanes, so the two variants return the same value bit for bit (tested on fixtures, random rows and corner cases). With one token `matmul` runs that dot per row; from four tokens on it runs the multi-token kernel: a weight chunk is unpacked once and applied to pairs of tokens whose 8-bit activations are stored interleaved, in blocks of 64 tokens so a block's activations stay in the caches, with the same lanes and epilogue, so its results equal the per-token dots' as well.
- In the AVX2 prompt path, the activation buffer stores the pairs for each 16-value group next to each other. Each row uses at most 32 pairs of stack accumulators and the output tile covers only the active block. Q4_K and Q5_K apply the same integer minima to every pair. vLLM's `vllm/model_executor/kernels/linear/mixed_precision/cpu.py` can repack the weights. This engine packs activations so the weight map stays shared.
- The scalar kernels are the reference path; AVX2 with FMA is chosen at runtime through `kernels::isa()`, which finds the instruction set once per process (`avx2`, `fma` and `f16c` together), with no `target-cpu=native` or AVX2 compile flag. Each operation has one root (`kernels/<op>.rs`) whose public function is the only entry and records its time; the variants live beside it (`<op>/scalar.rs`, and `avx2.rs` where one exists).
- `kernels::embedding` takes all token IDs for the step, as vLLM's `VocabParallelEmbedding.forward` does. The scalar path dequantizes the selected rows of the mapped weight in token order.
- `kernels::attention` is one call per step over every sequence, the packed form of vLLM's `cpu_attention_with_kv_cache`: query token `i` of a chunk attends to positions `0..=seq_len - q_len + i`. `kernels::kv_store` (vLLM's `reshape_and_cache`) writes the step's key and value rows at the slots the runner computes once per step (`ForwardContext.slot_mapping`). `Config::kv_cache_dtype` selects `Q4` (the default, 16 values in 10 bytes) or `F16` (16-bit reference). vLLM's `vllm/config/cache.py` generally follows model dtype in auto mode. Here Q4 is the deployment target regardless of the GGUF weight format. A head width that is not divisible by 16 defaults to F16 and rejects explicit Q4. Only the kernels pack and read the cache; each format has a scalar and an AVX2 write and read, which agree byte for byte and value for value.
- For AVX2 attention with four query heads per KV head and a head width divisible by 16, all four queries share each Q4 unpack or F16 conversion. Each head keeps its own online softmax and reduction order. As in vLLM's `csrc/cpu/cpu_attn_impl.hpp` and `cpu_attn_vec.hpp`, queries share a KV head. Here we read the paged cache in groups of 16 values and keep the single-head path when there are fewer token and KV head pairs than workers. A single Qwen3.5-0.8B decode token can use both KV heads on two threads.
- `kernels::delta_net` (the shape of vLLM's `cpu_gdn_attention_core`) takes the step's token rows, the per-sequence offsets `[B+1]` and every sequence's state pages for its group, lent by one method (`CacheStore::state_pages`): the pieces a sequence reads are shared and read-only, the pieces it writes are its own. No kernel takes an engine type, so each can be tested on plain buffers without a model. Both delta-net variants are checked against a plainly written per-token reference and against each other, value for value; the AVX2 one reads and writes each state value once per token and spreads a token's rows over the kernel threads.
- Delta-net prefill reads the causal convolution window directly from the current sequence's QKV rows. Only the missing left edge comes from the previous state. Write the final `kernel - 1` rows to the fragmented state once per step. vLLM's `vllm/model_executor/layers/mamba/ops/cpu/gdn_attention.py` also uses a prefill window. Here the recurrence still runs in token order with the same arithmetic on both CPU paths, and uses the existing QKV buffer.
- The operations on single tokens also take the whole step, as vLLM's operations do: `rms_norm` (rows of one length at one stride), `fused_add_rms_norm` (vLLM's operation of that name: the residual receives the sum, which is then normalized in place) and `rotary_embedding` (vLLM's `ops.rotary_embedding`: every token at its own position, the cosine and sine computed once per position). The model and the layers hold no loop over tokens.
- `Config::num_threads` (default: the cgroup's CPU quota, else the CPUs available) sets the size of the thread pool the model runner owns (`kernels::threads`), and the model's forward runs inside it. The pool is the engine's own: its workers stay alive, take pieces one at a time from a shared counter (so a slow thread simply takes fewer), and wait briefly for the next kernel before sleeping, so they sleep only while the engine is idle; a piece that panics fails the step. `kernels::pieces` says how many pieces a kernel asks for: one per thread at two or three threads, four per thread from four (measured on this Mac's four fast and six slow cores), each at least a minimum size so that claiming costs nothing against the work. `matmul` splits output rows. `attention` splits tokens and head groups, asking for eight pieces per thread from 32 tokens so the longer histories at the end of a chunk can run in parallel. Every head is computed whole on one thread, so every thread count gives the same logits (tested).

### Config
- `Config` holds only what the client sets, every field optional: scheduling (`max_model_len`, `max_num_batched_tokens`, `max_num_seqs`, `long_prefill_token_threshold`), the cache (`block_size`, `kv_cache_dtype`, `enable_prefix_caching`, `enable_mamba_shared_prefix_checkpoint`, `memory_limit_bytes`, `memory_utilization`), `num_threads`, `kv_connector`, `local_ssd`, `metrics_prefix`, `log_level`, and the waiting room (`max_num_queued_reqs`, `max_num_queued_tokens`, both unset by default). `Config::resolve` turns it, with the model's `ModelInfo`, into an `EngineConfig`: a `CacheConfig` (`bytes_per_block`, `block_size`, `kv_cache_dtype`, `num_blocks`, `enable_prefix_caching`, `enable_mamba_shared_prefix_checkpoint`) and a `SchedulerConfig` (the four scheduling settings).
- Defaults: `max_model_len` is the smaller of the model's context length and what one sequence holds alone in the pool — its key/value blocks and two live state pages per group, `(num_blocks − 2 live pages) × block_size` tokens; the page kept at a boundary is reclaimed under pressure and never decides serviceability. A set value above either is refused; `max_num_seqs` 4; `long_prefill_token_threshold` 8; `block_size` 16; `memory_utilization` 0.9; `enable_mamba_shared_prefix_checkpoint` on, and refused without `enable_prefix_caching`.
- The pool takes what is left of the memory limit (the cgroup's, or `memory_limit_bytes`) times `memory_utilization` after the weights, the logits rows, a 64 MiB runtime allowance and the step buffers, in whole blocks; the step budget is the tokens that fit in an eighth of the memory left after the model, and at least `max_num_seqs`. Settings are refused unless the pool holds three state pages per group and one key/value block for each of `max_num_seqs` sequences.

### Cache
- Paged key/value cache: one block table per sequence; one block id for a block in every attention layer; `block_size` tokens of rows per block. Every pool block has the same bytes (196,608 with F16 or 61,440 with Q4 for Qwen3.5-0.8B and 16 tokens) and every cache group reads its own pages from the same bytes; a state page (1,122,304 bytes) spans six F16 blocks or nineteen Q4 blocks that need not be adjacent. vLLM v1 instead grows the key/value page until it matches a state page (1,680 tokens for this model).
- `BlockPool`: the blocks' reference counts, the free queue in release order (least recently used first, as vLLM v1's `FreeKVCacheBlockQueue`) and the key/value blocks kept under their hashes. `KVBytes`: the bytes, owned by the model runner alone; nothing else reads or writes the cache.
- One manager per kind of cache group under a `KVCacheCoordinator`, as vLLM v1's `SingleTypeKVCacheManager`s: `FullAttentionManager` grows key/value tables and keeps full blocks reusable by hash; `RecurrentStateManager` hands out two state pages per sequence and keeps the pages written at a block boundary under the boundary's hash.
- A sequence's `BlockTable` is indexed by token block. Each `StatePage` lists pool blocks in state layout order. Keeping the two distinct lets us use small KV blocks without gaps for missing states in a position-indexed table. The sequence's step number selects one live page to read and the other to write. A write to a page still held elsewhere gets a private replacement.
- `KVCacheManager::admit` and `prepare_step` share one `allocate_slots` reservation across cache groups. The scheduler needs only success or failure because the sequence already holds the allocation that the runner reads. The recurrent manager records the pages it takes from the pool. As with vLLM v1's `take_new_block_ids`, `submit_batch` drains that list separately via `take_zero_pages`. The runner clears those pages before connector loads and leaves borrowed state intact. vLLM's `MambaManager` skips allocation-time zeroing because its kernels know whether a sequence has initial state. Our scalar kernel still reads the initial page on a cold start.
- Prefix cache, as in vLLM v1: each full block is hashed together with the hash of the blocks before it (`hash_block_tokens`), so a chain of hashes names a prefix; after a step, full key/value blocks stay reusable under their hashes, and a new block takes the least recently released one. A prefix lookup is a probe that holds nothing (`get_computed_blocks`); admission commits it with one reservation covering the borrowed blocks, the rest of the prompt and the state pages, and each further step reserves its pages before the runner sees them (`prepare_step`).
- `Config::enable_prefix_caching` switches the whole local prefix cache, key/value blocks and boundary state together. A configured connector adds boundary state for its store, and prompt steps then end at block boundaries too: the prefix probe runs only while the local prefix cache is on, and the scheduler asks `keeps_boundary_state()` before ending a prompt step at a block boundary.
- Key/value blocks alone are not reusable, because the delta layers need the state at the boundary. A waiting sequence resumes only at a block boundary where both the key/value blocks of its prefix and that boundary's state pages are held, starting with that many tokens read. A prompt chunk ends at a block boundary when boundary state is kept, so the state at its end exists; a step ending at a boundary keeps its state pages under the same hash, one rolling boundary per sequence, plus the shared-prefix policy below. A request's last token is never restored: it is read again for its logits.
- Shared-prefix checkpoint, as vLLM's `enable_mamba_shared_prefix_checkpoint`: the prefix probe (`get_computed_blocks`) also reports the shared-prefix junction, the key/value blocks a request found beyond what it can resume from, because the state at that boundary does not exist yet; an earlier request with the same tokens stopped there. A prompt chunk that would cross its sequence's junction (`Sequence.shared_prefix_boundary`) ends there, and the state that step writes is kept under the boundary's hash as a shared-prefix checkpoint, which the sequence's next boundary does not retire and only the pool's need removes, least recently used first. The scheduler stops at a junction and the manager keeps one under one rule (`shared_prefix_checkpoint()`), so a stop is never made where nothing will be kept. In a pool too small to hold the checkpoint and the cached blocks, a later request resumes from nothing, as without the setting, and answers the same.
- Before a junction is known, a cold prompt may leave one additional recurrent checkpoint across the pool when `enable_mamba_shared_prefix_checkpoint` is on. Keep the last naturally completed boundary with at least 128 tokens before it and 128 prompt tokens left. The latter allows for an unknown private suffix. A prompt that fits in one chunk has no such boundary. A sibling can resume there if all of its KV blocks still match, then learn the exact junction. An overlapping request that publishes the same boundary leaves the fallback in place. A confirmed shared junction can promote it to a regular checkpoint. Prefer evicting the fallback over any regular checkpoint. It costs at most 18 × 19 Q4 blocks (about 20 MiB) within the existing Qwen3.5-0.8B pool at block size 16. The latest checkpoint remains available for connector saves. vLLM v1's `core/single_type_kv_cache_manager.py` and `core/kv_cache_manager.py` support sparse hits and shared junctions. Here the single fallback bounds the cost of keeping speculative prefix lengths across 18 recurrent groups without adding cold forwards.

### Scheduler
- `Scheduler::schedule` follows vLLM v1. Running sequences come first in arrival order, each reading its remaining prompt or one new token within `max_num_batched_tokens`; a prompt still being read takes at most `long_prefill_token_threshold` tokens in a shared step and any number alone. Waiting sequences are admitted in arrival order while `max_num_seqs` allows and the pool can hold the whole prompt, which the sequence reserves. When a running sequence cannot get a block, the newest running sequence is preempted: its blocks are freed and it returns to the head of the waiting queue.
- With local recurrent checkpoints enabled, a waiting prompt can identify a shared junction before the first request publishes it. Use the block-aligned stop in vLLM v1's `core/sched/scheduler.py`. Here the scheduler compares the chained hashes of overlapping prompts to save at least 128 additional tokens of CPU prefill. It can shorten an unsubmitted chunk and return that budget to unrelated work. The waiting request holds no blocks and probes again on each pass, so only completed state can be reused. A removed leader creates no dependency. Connector hits take priority and the final token always runs for logits.
- `Batch::prepare` reads the reservations without changing progress. After submission, `Scheduler::update_after_schedule` records the tokens and samples in flight. `Scheduler::update_from_output` retires each row once, even on abort or an early stop. Only confirmed token ranges and completed step counts go to the cache. As in vLLM v1 the scheduler handles lookahead. Here the computed count advances on completion, so the cache cannot publish a speculative token.
- A request that needs more blocks than the pool holds fails `EngineCore::step`; the front end reports it on every request in flight.

### Engine core, executor and front end
- `EngineCore` owns the scheduler, the sequences and `KVCacheManager`: `EngineCore::new` runs it in process (`step` on the calling thread), and `EngineCore::start` on its own thread and returns `EngineCoreClient`. Requests and aborts arrive as `EngineCoreMessage` on its input queue, from any thread.
- The executor thread owns the `ModelRunner`, the model and `KVBytes`. The core hands it a `Batch` (tokens grouped by sequence, block tables, state pages, how each row is sampled); the executor runs the model and samples each row, so logits never cross threads.
- The core schedules ahead, as vLLM v1's async scheduling does: `step_with_batch_queue` prepares the next step while the model runs the previous one, with at most two batches in flight (`MAX_CONCURRENT_BATCHES`, vLLM's default `max_concurrent_batches`); a decoding step's token is a placeholder (`model_runner::PLACEHOLDER`) that the runner fills from the previous step's sample.
- Rules: a sequence never has a step past its length, nor more than two steps in flight; while a batch is in flight, the scheduler takes no blocks from another sequence and releases a finished sequence's blocks only once no step in flight reads them; the runner drops a step scheduled for a sequence that the previous step ended.
- `AsyncLLM` owns the tokenizer, `OutputProcessor` and `EngineCoreClient`. Its output handler runs on the core thread at step completion, so collectors and string stops progress independently of readers without adding another thread. Direct `EngineCore::start` callers still receive the raw output queue. `add_request` returns a collector, `get` waits for it and `process_outputs` reports how many output steps ran since the previous poll. `generate` streams results and `generate_all` returns the final one. `abort` ends each reader with an abort output. Dropping the engine waits for its last request. `AsyncLLM::memory` reports the model, cache, step and connector buffer bytes.
- Direct core construction checks the resolved context against the pool again. Terminal release drops the request buffers once all batches and saves have drained. Preemption retains the request for replay.
- A request is validated and admitted on the caller's thread before anything is queued (`Admission`): an empty or overlong prompt, a token outside the vocabulary, an invalid sampling setting or a duplicate live request id is refused without stopping the engine, and the prompt must fit what one sequence holds alone — its key/value blocks and two live state pages per group. A stop string that ends a request at the front end reaches the core through the abort path (`reqs_to_abort`, as vLLM's `OutputProcessorOutput`) but is booked as a stop, and a dropped `generate` stream aborts its request; `max_num_queued_reqs` and `max_num_queued_tokens` optionally cap the waiting room.
- `OutputProcessor::process_outputs`, the only loop over a step's outputs, decodes new tokens as they arrive (as vLLM's `IncrementalDetokenizer`) and builds `RequestOutput { request_id, prompt_token_ids, outputs: [CompletionOutput { index, text, token_ids, finish_reason, stop_reason }], finished, num_cached_tokens, metrics }`.
- A sequence keeps only `SamplingMetadata` for the worker. Sampled rows share the immutable stop-token IDs across batches and carry their own RNG state and length decision. The front end owns text stops.
- `SamplingParams`: `output_kind` is cumulative (default), delta or final only; temperature sampling takes an optional per-request seed. `stop` strings end the request once its text contains one (text cut before the string unless `include_stop_str_in_output`), and `stop_token_ids` ends it when one is sampled; `stop_reason` names what stopped it.

### Metrics and logging
- The engine fills plain stats structs at each stage and hands them to every attached stat logger, as vLLM v1's `StatLoggerBase` behind its `StatLoggerManager`: `SchedulerStats` (with `PrefixCacheStats`, tokens counted at admission) after a step, `IterationStats` (with `FinishedRequestStats`) for a step's outputs and for an abort path's finished requests. `record` runs once per booked step, `log` right after every `record` (a logger with a period emits there, so an idle engine emits nothing), and `log_engine_initialized` once, when the core builds its loggers. Two consumers: the Prometheus `Metrics` always, and `LoggingStatLogger` only at debug level, which writes one summary line every 10 s in vLLM's `LoggingStatLogger` wording (average prompt and generation throughput, running and waiting requests, cache usage, prefix hit rate) and one startup line naming the model, `max_model_len`, the block size, the pool blocks and prefix caching. A tracing consumer, and a way to attach one from outside the engine, are deliberately left for later.
- `metrics.rs` keeps the 16 metrics of vLLM v1's list with vLLM's names, labels, types and meanings: the running, waiting and cache-usage gauges; the prompt, cached-prompt, generation and prefix-cache token counters; `request_success` by `finished_reason` (`stop`, `length`, `abort`); and the per-request histograms — time to first token, and the queue, prefill, decode, inference, end-to-end and time-per-output-token intervals — over bucket lists sized to this engine's range and its long tail: dense from one second to a minute (a new 1,000-token prompt's first token after 30 to 40 s on the node, 0.13 to 0.22 s per token) and thin out to an hour for requests that wait behind others or read their cache from a remote store, where vLLM's defaults cover GPU timings and sub-second steps, the same choice vLLM's `custom_histogram_buckets` setting offers. Every name is the prefix followed by vLLM v1's name — `slm:` by default, so this engine and a real vLLM scraped into one Prometheus do not collide, with `vllm:` or none through `Config::metrics_prefix`. Every metric carries `model_name` (the GGUF `general.name`) and `engine` (the engine's ordinal in the process). One monotonic clock stamps arrival (on the caller's thread), queued, first scheduled, first and last token; preemptions stay inside the intervals, and `EngineCore` records on its own thread, handing the metrics out through the client and the front end. A request the front end stops with a stop string the core books as `stop`, as vLLM's front end records its own reason. Each `RequestOutput` carries the request's timings so far in `metrics`, as vLLM's `RequestOutput.metrics` does. `Metrics::render` writes the Prometheus text format itself.
- Differences from vLLM v1: no GPU, speculative-decoding or connector metrics and one waiting gauge that includes requests awaiting SSD loads; no HTTP endpoint in the engine; the text format is rendered by the engine instead of a Prometheus client library; one monotonic clock for all timestamps, where vLLM mixes a wall-clock arrival with core timestamps; and the blocks only checkpoints hold count as free in `kv_cache_usage_perc`, as vLLM's free queue holds its cached blocks.
- Logging follows vLLM: `Config::log_level` (none by default) is applied once when an engine starts and only raises the level the process logs at. The program decides where lines go by installing a logger, and `logging::init` is the one offered for command-line programs, which prints the engine's lines only. The engine's lines — a `debug!` per step naming its sequences, tokens, the time of each part (scheduling, forward, sampling) and the time of each kernel family inside the forward, and the summary logger's startup and periodic lines (the startup line also names the kernels it runs) — are gated on the engine's own level, so a default engine stays silent even under a host that logs debug. The scheduling timer includes batch preparation and stops before executor submission in both modes, since inline submission also runs the model and sampler.

### KV connector
- A KV connector moves cache blocks between the pool and a store outside the engine, as vLLM v1's `KVConnectorBase_V1` does. The local cache is never a connector: every request goes through the pool and the managers, and a connector is a second store reached through them.
- On the core's thread, `SchedulerConnector::get_num_new_matched_tokens` reports whole blocks beyond the local hit, excluding the last token. A pending save for those tokens makes the request wait. Only after `admit` succeeds does `schedule_load` receive the external KV suffix and private state destinations. `build_connector_meta` yields the next batch's work.
- A pending lookup defers only its own request. The core polls after 1 ms if it has nothing else to run. With local caching on, an imported prefix becomes locally reusable only after the first batch succeeds. Lookahead for that request waits so it cannot overwrite the loaded state before publication. The pool indexes duplicate physical KV copies until each is evicted, as in vLLM's `BlockHashToBlockMap`.
- As in vLLM v1's `get_block_ids_for_computed_tokens`, `request_finished` receives only completed blocks. `KVCacheManager::reserve_save` pins the state at the last full boundary, even when that boundary is a shared junction. The cache tracks the sequence slot and extra holds by request id until the connector declines the save or acknowledges it via `saves_done`.
- `WorkerConnector` (the executor's thread): `bind_connector_meta`, `start_load_kv` (fills the blocks before the model reads them) and `wait_for_save` (stores after the model wrote them). Synchronous connectors complete with the batch. Asynchronous connectors also poll loads after forward. With no model work the core can submit an empty transfer batch, polling after 1 ms when no transfer can advance.
- `BlockRef::from_groups` flattens the groups for both transfer directions. Each `BlockRef` pairs a pool id with a token hash and a kind, either `KeyValue` or `State { group, fragment }`. The fragment index preserves state layout across nonadjacent blocks. A store hit requires the KV prefix and every fragment of every group at its final hash. A connector keeps boundary state even with the local prefix cache off.
- Like vLLM's UMBP connector, `memory_store` checks residency before taking a save. It skips stored and pending keys, including individual state fragments, and declines an empty save. A pending state fragment counts for lookup even when the KV is already stored.
- `Config::kv_connector` names a connector from the registry that `kv_connector::register` fills. No connector is enabled by default. The built-ins are `memory_store` and `local_ssd`.

### Local SSD connector
- `Config::local_ssd` selects `local_ssd`. Each engine owns a temporary file capped at `capacity_bytes` rounded down to whole pool blocks. vLLM v1's `vllm/v1/kv_offload/tiering/fs/manager.py` supports cross-process reuse. Our file and index last one engine lifetime to keep model identity and cache layouts isolated. The scheduler evicts idle slots least recently used first.
- vLLM v1's native offloader defaults to `on_compute` and prompt-only storage. Its `offloading/scheduler/store_triggers/boundary.py` can capture a finished decode checkpoint. Here normal completion triggers the save of missing confirmed full blocks and the last complete recurrent checkpoint, including decoded tokens. One checkpoint per finish limits writes on a drive shared with model weights. No save on abort, preemption, missing boundary or insufficient space.
- Once no forward can use them, release both live state pages and the KV tail. Acknowledgement via `saves_done` releases the remaining pool holds after staging. The writer owns the copies then. It acknowledges file jobs in order even if a request ID has been reused. Until success, the index keeps their slots pending. Failed writes publish nothing.
- As in vLLM v1's `vllm/v1/core/sched/scheduler.py` (`WAITING_FOR_REMOTE_KVS`), a loading sequence holds private destinations and yields its forward slot. Reads start after admission. The runner installs blocks after zeroing. `get_finished` reports a load only after the last block. Aborts retain destinations until then. A failed read discards the import and retries locally. With local caching on, a duplicate waits for publication after the first successful forward.
- Separate reader and writer threads own independent file cursors. Only the runner touches `KVBytes`. Each direction circulates up to 16 buffers with a 4 MiB target and at least one block. `Config::resolve` subtracts both windows before sizing the pool. Active sequences still fit in RAM.

### Files and tokenizer
- A model file is a local GGUF path, used as it is, or `owner/repo:file.gguf` or `owner/repo@commit:file.gguf`, downloaded once into the Hugging Face cache and reused. Tests use `models::qwen35::MODEL_QWEN3_5_0_8B`, pinned to one commit.
- `Tokenizer::from_gguf` builds a byte-level BPE tokenizer (`encode`, `decode`) from the file's tokenizer metadata and the splitting rule named in `tokenizer.ggml.pre`; `tokenizer.rs` keeps the table of rules (`qwen35` only), because the GGUF stores the rule's name and not the rule.
- Chat rendering stays with the caller. Like vLLM v1's `vllm/renderers/hf.py` and `vllm/renderers/params.py`, prepare structured messages before inference. The optional `chat` feature offers `chat::ChatTemplate::from_gguf`. It compiles the GGUF's `tokenizer.chat_template` once using MiniJinja with Python string methods and a per-render work limit. Only the template and special-token strings survive the header. We have no Python tokenizer dependency or implicit ChatML fallback. A missing or invalid template fails chat. Raw `AsyncLLM` requests and `slm generate` require no template.
- `ChatTemplate::render` takes serializable messages and `ChatOptions`. The default requests a new assistant turn and leaves `enable_thinking` undefined. Pass the rendered prompt directly to the engine for tokenization once. `slm chat` and the benchmark adapter share this renderer. The speed harness sends `chat_template_kwargs.enable_thinking=false` to every Qwen server and records it for new runs. Historical results retain their original prompt formatting and timing measurements.

## Working process

- Build one phase at a time, in the table's order: a short design discussion, implementation, then the gate passes before the next phase.
- vLLM v1 source is the reference for every shared mechanism; read it before designing and record where this engine differs and why.
- Interfaces change only when a later phase needs it; each change is discussed first.
- Idiomatic Rust with few comments (only where the code cannot say why); an option not built yet carries a `TODO` naming its phase; command-line output is one short line per result.
- The owner reviews every change before it is pushed; no push to `main` without explicit confirmation. Local commits are fine.
- A phase's decisions sit in its row while it is open; when it is done, what still holds moves into Design and the row shrinks to a line.

## Testing

| Where | Runs |
|---|---|
| Mac (arm64), `cargo test` | Scalar path; AVX2 tests skip when the CPU lacks AVX2 |
| CI, x86_64 Ubuntu | Full tests in release mode; AVX2 tests run when the runner has AVX2 with FMA. Downloaded crates and compiled dependencies are cached between runs (`Swatinem/rust-cache`) |
| Mac, Docker under the pod limits (2 CPUs, 1 GiB), the harness in `benchmark/` | The speed gate: the engine's x86_64 image against llama.cpp's x86_64 image, both run through the Mac's translation, at 256, 1,024 and 2,048 tokens |
| Mac, x86_64 Linux container (`rust:1.98.1-slim-bookworm` for amd64, run with `docker run --platform linux/amd64`; the repository mounted at `/src`, named volumes for the cargo registry and the target directory, the Hugging Face cache mounted as `HF_HUB_CACHE`) | The AVX2 kernels: `cargo test --release` over the whole suite (8.5 minutes from a cold build through Rosetta, 2026-12-31), and the Phase 5 speed numbers |
| F16 reference parity | 8 prompts, 32 tokens each, from llama.cpp's server at temperature 0 (`tests/fixtures/generation_qwen35.json`; `cargo test --release`). The engine is fed llama.cpp's tokens and compared at each of the 256 steps: (1) wherever llama.cpp's top two candidates are 0.3 or more apart, the same top token; (2) the log-probability of llama.cpp's top token differs by a median of at most 0.05 and never by more than 1.0. Whole sequences are not compared, because rounding inputs to 8 bits makes any two implementations differ at close calls: 3 to 5 of 8 sequences are equal between any two, and the largest gap at a differing choice was 0.217. Measured 2026-12-28 (scalar, Mac): 234 of 234 clear steps equal, 250 of 256 overall, median drift 0.009, largest 0.36 |
| Model file | The Hugging Face cache folder is `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`; the endpoint is `HF_ENDPOINT`, else `https://huggingface.co`. CI restores the cache folder under a fixed key |

- CI and local runs check correctness. The Phase 5 speed gate was measured with the benchmark harness in `benchmark/` in Docker on the Mac under the pod limits, the engine's x86_64 image against llama.cpp's own x86_64 image, in three rounds recorded in `benchmark/results/`. VPS performance remains unverified.
- A change is committed after `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --release` pass.

## Phases

Phases 0 to 5 passed their original gates. Phase 5 remains active for reliability, time to first token (TTFT) and prefix reuse. Phase 6 and all later phases are to be determined.

| Done | Date | What it left behind |
|---|---|---|
| 0 | 2026-12-28 | The Cargo skeleton, CI and the local AVX2 probe |
| 1 | 2026-12-28 | The GGUF reader and the tokenizer, which matches llama.cpp; Qwen3.5-0.8B is the first model |
| 2 | 2026-12-28 | The scalar Qwen3.5 forward, greedy sampling and `slm-cli`; the generation parity was met. Mac, release mode, one thread: 2.2 tokens/s and 670 MB peak resident memory for 16 tokens |
| 3 | 2026-12-29 | The engine under Design; then the cache split into pool, bytes, managers and `KVCacheManager`, and the KV connector seam with `memory_store`. The optional local SSD connector was added separately. Metrics are in Phase 4 |
| 4 | 2026-12-31 | The metrics module and the per-step debug line's timings, under Design's "Metrics and logging" |
| 5 | 2026-12-31 | Under Design's "Kernels": the AVX2 kernels (dot products, the multi-token prompt kernel, delta net, attention over the 16-bit and the 4-bit cache), the engine's own thread pool and the piece rule, the 4-bit cache as a setting, and the weight lock. Measured in Docker on the Mac under the pod limits, the engine's x86_64 image against llama.cpp's own x86_64 image: 60.1 against 61.8 ms per generated token at 1,024 tokens and 65.3 against 67.6 ms at 2,048 (the scalar engine before Phase 5: 801 to 901 ms); reading a new prompt 38.5 against 25.2 s at 1,024 and 81.4 against 50.9 s at 2,048, so 1.5 to 1.6 times llama.cpp there. Not built: anything for the VPS node itself, which needs a run on the node; and the TTFT follow-up below |

| # | Builds | Gate | Status | Decisions |
|---|---|---|---|---|
| 5 | Reliability and TTFT for fresh and shared prompts | Keep generation parity and the original decode gate. Measure cold, second and subsequent requests separately under the same CPU and memory limits. | In progress | Use Q4 by default in the library and CLI and optimize it first for the VPS. Keep F16 as an explicit parity reference. Report Q4 answer agreement separately from drift on identical histories. Prioritize prompt matrix multiplication and retention of reusable recurrent state. A target-node measurement remains open. |
| 6 and later | To be determined | To be determined | Deferred | To be determined |

Run generation checks on both the default Q4 and explicit F16 paths. On native x86_64 AVX2 the F16 cache matched all 234 clear llama.cpp decisions. Running the same fixture with Q4 matched 230 of 234, with median log-probability drift 0.017 and maximum 0.509 over all 256 steps. Require all clear steps to match for F16. For Q4, guard against an increase in the four observed clear disagreements. Apply the same log-probability limits to both. Keep deployment benchmarks explicit about cache format and separate from the weight quantization.

Earlier Phase 5 experiments on the Mac included llama.cpp's tiled prompt kernel (a port of its micro-kernel, worth perhaps a quarter of prompt `matmul`); the four query heads of one key/value head attending together in one piece so each cached row is read once (about 4% of a generated token and 2.5% of prompt reading at a 2,048-token context); the delta net's dot products accumulated in 32-bit (changes the rounding of the recurrent state, which accumulates over a whole generation; about a tenth of prompt reading) and its chunked form (one layer over a block of tokens, the state kept in the caches); merging the projections that share an input (under 1% at two threads with the engine's own pool); vectorizing the norm and activation operations (under 1% of a step). Tried on this Mac and not kept, each with its measurement in the commit history of the branch: the AVX2 attention in llama.cpp's flash-attention arithmetic (32-bit sums and a vector exponential; not faster, since the attention is bound by reading the cached rows); interleaved pair activations without token blocks (the prompt `matmul` 7% faster, the delta net 10 to 16% slower through its cache footprint); huge pages for the weight map (no change). Also measured and left as designed: a state page is zeroed before it is written (36 MiB per request on this model, a few milliseconds by arithmetic, not measured; not worth removing); finer pieces at two threads (a loss of 4 to 6% per generated token, so the piece rule gives one piece per thread there); the step budget (blocks of 64 tokens make the per-token cost flat in the step size)

## Requirements

| # | Requirement | How we check it |
|---|---|---|
| 1 | Comparable performance | Within 20% of llama.cpp's generation speed, and the same answers at temperature 0 on a fixed prompt set, with the same model file, hardware and cache storage on both sides |
| 2 | Structure like vLLM v1 | One step loop, a scheduler, a model runner and a block manager; one process with one copy of the model |
| 3 | Prefix caching, batching and streaming are on by default | With default settings, a new request joins the running step and a follow-up turn skips the tokens it has already read. slm-server#20 asks for a setting per feature; changed 2026-12-28: batching is always on as in vLLM v1, and prefix caching is on by default with `enable_prefix_caching` as the switch |
| 4 | CPU only, can use several cores | Thread count is a setting, or defaults to the CPU amount given to the process; the result is the same for any count |
| 5 | Speed per request matters more than throughput | Small batches (under 4) and long requests with many turns and tool calls, judged by time to first token and time per token for one request |
| 6 | Library only, no web server | A library plus a small command-line tool for tests; any HTTP API lives in the application that uses it |
| 7 | Observability like vLLM v1: metrics, almost no logs | For every shared feature, the matching statistics of vLLM's [metrics list](https://docs.vllm.ai/en/latest/usage/metrics/) with vLLM v1's names, labels, types and meanings, behind this engine's `slm:` prefix by default: tokens read, generated and reused from cache, cache hit rate, running and waiting requests, cache fullness, and per request the waiting time, prompt read time, generating time, time to first token and time per token. The engine defines the metrics and the application serves them at `/metrics`. No log line per request or step by default; a debug setting adds one line per step with the time of each part |
| 8 | Model order | Qwen3.5-0.8B first. Timing of any later model work is to be determined. slm-server#20 names Qwen3-0.6B first; the order changed on 2026-12-28 |
| 9 | KV cache precision | Use the Q4 default for VPS tuning. Set `Config::kv_cache_dtype` to `Some(CacheFormat::F16)` for the control. At 2,048 tokens Qwen3.5-0.8B uses 7.5 MiB for Q4 attention rows or 24 MiB for F16. The recurrent state stays at full precision. The engine still sizes its pool to the memory budget. Q4 buys capacity within that pool. |

## Limits

| # | Limit | Today's value |
|---|---|---|
| 1 | Minimal memory footprint | At or below today's use, under the pod limit of 1 GiB. Few dependencies; written in Rust. Planned savings: the 4-bit cache and Qwen3.5-0.8B |
| 2 | Limited CPU cores | 3 cores on the node, 2 for the pod. The pod sees 256-bit AVX2 and FMA only. Sustained CPU use is limited by the hosting plan, so speed tests stay short |
| 3 | Model support | Qwen3.5-0.8B (the 532 MB `Q4_K_M` file) and Qwen3-0.6B (the 484 MB file now in production); no other model families |

## Target node

Recorded read-only inside the running model server pod on 2026-12-25.

- The CPU is an AMD EPYC-Genoa with 3 cores on the node and 2 for the pod. `avx2` and `fma` are present; `avx_vnni`, `avx512f` and `avx512_vnni` are absent, because the virtual machine does not expose the 512-bit instructions that the processor family supports. A plain version and a 256-bit AVX2 version are planned; no 512-bit version is needed.
- The cluster's other node reports no CPU model, and the model server does not run there.

## Performance baseline

Measured on 2026-12-25 on the production node: llama.cpp with Qwen3-0.6B (484 MB, the file in production) and a prompt of about 1,260 tokens. The production server runs llama.cpp behind the Python server with 2 threads and cuts the answer at 96 tokens. The second server is llama.cpp's own server under the pod limits (2 cores, 1 GiB), with the answer cut at 128 tokens; its numbers are lower bounds, because it took 450 to 510 MiB that the node did not have.

| Measure | Production server | Second server |
|---|---|---|
| Reading a new prompt | 36 to 37 s (about 34 tokens/s); the whole request took 49 to 52 s | 35.6 tokens/s with 1 thread, 41.9 with 2 |
| Generating, one request | 6.6 to 7.6 tokens/s (131 to 152 ms per token) | 4.5 tokens/s with 1 thread, 4.0 with 2 |
| A follow-up turn sharing the prompt | First token after 2.1 s; the whole request took 15.0 s | 1,260 tokens reused and 11 read again, then 5.2 tokens/s with 1 thread and 4.1 with 2 |
| Three requests at once, context 512 each | Not measured | 1 thread: 4.8 to 5.0 tokens/s each, 12.4 in total; 2 threads: 5.7 to 6.1 each, 14.3 in total |
| Memory | 612 MiB of the server's own data; 905 MiB peak resident | Peak 863 MiB with 1 thread and 833 MiB with 2; 814 to 816 MiB for three requests at once |

- The model file does not stay in node memory: two requests with fresh prompts read 10.4 GB from disk to generate 192 tokens, about 54 MiB per generated token. The node has 545 MiB of swap, 210 to 272 MiB of it in use.
- A second thread improved prompt reading by less than a fifth and made generating slower. Three requests together produced about three times as many tokens per second, with each request keeping most of its speed.
- What the engine can gain: less memory of its own (a 4-bit cache of 63 MiB instead of 224 MiB, small work buffers, no Python runtime), while the model file stays in memory. Memory is the bottleneck, not compute; the speed gain is not measured yet.

## Out of scope

- A web server inside the engine
- GPUs, and tensor or pipeline parallelism
- Other model families
- Image input
- Serving many users at once
