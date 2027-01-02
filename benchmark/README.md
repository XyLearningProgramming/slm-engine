# CPU inference benchmarks

**Long prompts are still slow.** At 1,058 input tokens, slm-engine needed 13.67 s for the first token on a fresh server. llama.cpp took 6.86 s. By the third request, slm-engine reused 1,024 tokens and took 0.50 s. llama.cpp reused 546 and took 3.39 s.

![Time to first token on waves one and three and decode speed per stream with 1, 2 and 4 concurrent requests. The dashed vLLM series comes from an older run on different hardware.](results/20270102T135733/graphs/comparison.png)

## Native AVX2 · 2027-01-02

[Run 20270102T135733](results/20270102T135733/summary.md) · [Per-request data](results/20270102T135733/requests.jsonl) · [By wave](results/20270102T135733/waves.csv) · [Host and build](results/20270102T135733/meta.json)

### One stream

| Shared tokens | Server | First token, requests 1 / 2 / 3 (s) | Reused tokens, requests 1 / 2 / 3 | Decode (tokens/s) | Peak (MiB) |
|---:|---|---:|---:|---:|---:|
| 256 | slm-engine | 3.51 / 1.58 / 0.48 | 0 / 160 / 256 | 22.1 | 918 |
| 256 | llama.cpp | 1.91 / 1.77 / 1.85 | 0 / 0 / 0 | 25.5 | 704 |
| 1,024 | slm-engine | 13.67 / 3.05 / 0.50 | 0 / 832 / 1,024 | 20.9 | 946 |
| 1,024 | llama.cpp | 6.86 / 3.37 / 3.39 | 0 / 546 / 546 | 24.5 | 751 |
| 2,048 | slm-engine | 28.58 / 6.38 / 0.59 | 0 / 1,664 / 2,048 | 20.3 | 957 |
| 2,048 | llama.cpp | 14.01 / 3.68 / 3.67 | 0 / 1,570 / 1,570 | 23.1 | 759 |

- **Cold prefill** took 1.84–2.04× as long as llama.cpp to reach first text. On the second 2,082-token request we still needed 6.38 s to process 418 new tokens. llama.cpp needed 3.68 s for 512. [Issue #18](https://github.com/XyLearningProgramming/slm-engine/issues/18) proposes measuring the cost of each step around chunk boundaries.
- **Decode** was 12–14% slower in tokens per second across these three lengths. Single-stream peak memory was 195–214 MiB higher. The third request benefited most from the recurrent checkpoint at the shared boundary.
- **Concurrency** increased total output at a cost to each stream. With a 1,024-token prefix, slm-engine decoded 20.9 / 14.4 / 9.0 tokens/s per stream at 1 / 2 / 4 streams. Total output including prefill rose from 7.2 to 13.6 to 19.8 tokens/s.
- **Memory limit** · slm-engine finished all 18 starts. llama.cpp finished 13 of 15. At four streams it ran out of memory after the first wave at 1,024 and 2,048 shared tokens. The [full table](results/20270102T135733/summary.md) excludes partial starts from the medians.

### Reading the chart

The solid lines compare [slm-engine at `4cf7fa3`](https://github.com/XyLearningProgramming/slm-engine/commit/4cf7fa3af6fbedf661a66286afce90bd67fc3fdc) with llama.cpp b13880 on a local i7-11700K under WSL2. Docker pinned both servers to the same two physical cores, limited each to 1 GiB and disabled swap. Both used AVX2, two inference threads, Qwen3.5-0.8B Q4_K_M and their model's GGUF template with thinking off. The KV formats differed, Q4 for slm-engine and Q8_0 for llama.cpp. [VPS limits](VPS.md) were verified separately. No speed test ran on the VPS.

At one stream we alternated the two servers over three fresh starts each per length. Two and four streams and the separate F16 KV control had one start per configuration. Each start served three waves sharing a prefix, with one request per stream per wave. The template and distinct suffix added 34 tokens. Each response generated 64 greedy tokens.

The chart shows the median wait from sending a request to the first streamed text in waves one and three. The table includes the second wave, while the engine is still learning the shared boundary. Decode speed is the median per-request rate across all three waves, calculated as 63 divided by the seconds remaining after first text. The table gives the highest cgroup peak across starts, including the mapped model.

The dashed [vLLM CPU reference](results/20261231T120228/summary.md) uses one archived start per length and stream count on an Apple M4 with two CPUs and 6 GiB. It used Qwen3-0.6B FP16 and different chat formatting. Its values provide context only and never enter the current run's statistics.

## Memory

![Process RSS after startup and three requests, alongside the five groups of step buffers.](results/20270102T135733/graphs/memory.png)

The largest **container peak was 957.41 MiB** over all 18 slm-engine starts. A [separate one-stream probe](results/20270102T135733/memory.json) sampled the server's resident memory (RSS) at readiness and after each 1,058-token prompt with 64 output tokens. The [probe](bench/memory.py) reads `/proc/1/smaps` and identifies the cache by the unique anonymous mapping that matches the pool size within one page.

- **Mapped model** stayed at 507.85 MiB. The [tensor data](../src/weights.rs) accounts for 497.39 MiB, with the rest in GGUF metadata and padding.
- **Cache** grew from 4 KiB resident to 164.46, 305.84 and 314.35 MiB. The [pool](../src/engine/kv_bytes.rs) has 5,365 blocks of 60 KiB each. Attention KV for 1,024 tokens costs 3.75 MiB. One recurrent checkpoint across 18 layers costs 20.04 MiB (19 blocks per layer). Two live states per sequence and retained checkpoints share this pool. Released blocks can stay resident.
- **Other process memory** grew from 74.66 to 123.56 MiB. The final snapshot includes 65.64 MiB in the heap and 57.93 MiB in other mappings. RSS alone cannot split these pages among the tokenizer, activations, allocator, libraries and server.

### Activation buffers

[The engine](../src/engine/async_llm.rs) budgets **45.82 MiB per step** in this configuration. These buffers contribute to the process memory above. The [model](../src/models/qwen35.rs) reuses them across all 24 layers. Each token needs 27,680 floats (108.125 KiB). The one-stream budget holds 425 tokens, or 416 on a full 16-token block boundary.

| Buffer | Float32 values per token unless noted | MiB at capacity |
|---|---|---:|
| [Delta net](../src/layers/delta_net.rs) | 6,144 QKV + 2,048 gate + 2,048 output + 16 each for alpha and beta | 16.65 |
| [Attention](../src/layers/attention.rs) | 4,096 query and gate + 512 keys + 512 values + 2,048 gated output | 11.62 |
| Feed-forward | 3,584 gate + 3,584 up projection | 11.62 |
| Hidden states | 1,024 each for residual, normalized input and block output | 4.98 |
| [Logits](../src/engine/model_runner.rs) | 248,320 per sampled sequence | 0.95 |

[Matrix multiplication](../src/kernels/matmul/rows.rs) also needs temporary storage. For a 416-token step with 3,584 input features, the quantized activations, scales and partial sums take 1.62 MiB. The AVX2 pair buffer takes 224 KiB and the output tile up to 256 KiB. Delta net keeps a separate 24 KiB convolution buffer.

[Config](../src/config.rs) budgets 90% of the 1 GiB limit, including a 64 MiB runtime allowance. The engine reports 857.57 MiB for tensors, cache capacity and step buffers combined. The measured RSS after request three was 945.76 MiB. Use the container peak to size the pod.

## Architecture

```mermaid
flowchart LR
    app["Caller<br/>Formats the prompt"] -->|Text| front["AsyncLLM<br/>Tokenization and admission"]
    front --> core["EngineCore<br/>Scheduler"]
    core <--> cache["KVCacheManager<br/>Blocks and checkpoints"]
    core -->|Batch| runner["ModelRunner<br/>Forward and sampling"]
    runner <--> bytes["KVBytes<br/>Attention and recurrent state"]
    runner --> model["Qwen3.5<br/>Mapped GGUF weights"]
    model --> kernels["CPU workers<br/>AVX2 or scalar"]
    runner -->|Token IDs| core
    core --> output["OutputProcessor<br/>Decode and stop checks"]
    output -->|Stream| app
```

The CLI and benchmark adapter render chat templates. The Rust library takes the resulting text. The scheduler can prepare the next batch while the executor runs the current one. A prefix hit needs both the KV blocks and recurrent state at the same boundary.

## Reproduce on native x86-64 Linux

Use Docker with cgroup v2 and two CPU IDs on separate physical cores. Check `lscpu -e=CPU,CORE` before choosing the IDs. The pinned llama.cpp image keeps only the Haswell CPU backend. The harness checks the loaded backend, CPU quota, memory and swap limits. It evicts a private copy of the GGUF from the file cache before each start without flushing the rest of the host.

```sh
cd benchmark
uv sync --locked
model=$(uv run hf download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_K_M.gguf --revision 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0)
cargo build --locked --release --manifest-path server/Cargo.toml
image=slm-bench/slm-engine:$(git rev-parse --short HEAD)
docker build --target llama -t slm-bench/llama.cpp:b13880-avx2 -f server/Dockerfile.avx2 server/target/release
docker build --target engine -t "$image" -f server/Dockerfile.avx2 server/target/release
uv run python -m bench.avx2 "$model" --cpuset 2,4 --engine-image "$image"
uv run slm-bench report results/REPLACE_WITH_RUN_ID
```

To redraw both figures from the saved data, run `uv run slm-bench plot results/20270102T135733` in `benchmark/`.

<details>
<summary>Earlier Mac runs, server profiles and methodology</summary>

Benchmarks of the two existing CPU servers on the model this engine targets (Qwen3.5-0.8B) and on the model in production (Qwen3-0.6B), at the pod's limits, as the reference for Phase 5 and as a complement to slm-server issues #19, #20 and #22. Each framework runs with its best memory settings found by probing (quantized key/value cache, shared key/value pool, smallest weights copy), at three prompt lengths, with prefix caching on, and at 1, 2 and 4 concurrent requests.

## How to run (Mac, Docker Desktop)

```bash
cd benchmark
uv sync
uv run python -m unittest discover -s tests  # benchmark accounting, no containers needed
cargo test --locked --manifest-path server/Cargo.toml  # adapter, including the pinned GGUF prompt fixtures
uv run slm-bench prepare            # model files into the Docker volume (Qwen3.5-0.8B and Qwen3-0.6B Q4_K_M GGUF)
uv run slm-bench prepare --safetensors   # Qwen3-0.6B safetensors, for vLLM
uv run slm-bench corpus && uv run slm-bench prompts   # once: corpus and prompts cut to exact token counts
uv run slm-bench run --servers llamacpp-qwen35,llamacpp-qwen35-free,llamacpp-qwen06,llamacpp-qwen06-free,vllm-qwen06 --reps 2 --sweeps
uv run slm-bench build               # the slm-engine adapter image, from this worktree's engine source
uv run slm-bench pilot --server slm-qwen35-x86-q4 --length 1024 --conc 1
uv run slm-bench run --servers slm-qwen35-scalar --quick   # the engine under the pod's limits (256 and 1,024 tokens, 1 and 2 slots)
uv run slm-bench report results/<run id>
uv run slm-bench mlflow results/<run id>     # browsable index (SQLite store), then:
uv run mlflow ui --backend-store-uri sqlite:///results/<run id>/mlflow.db
```

`pilot --server <key> [--length L --conc N]` runs one cell; `fit` compares llama.cpp's ways of holding the weights; `plot <run dir> [<run dir> ...]` redraws the graphs, with several results directories in one figure (another machine, a later run, a new server); `VPS.md` has the commands for the production node.

## Method

### Servers

| Key | Server | Weights | Launch (beyond defaults) | Limit |
|---|---|---|---|---|
| `llamacpp-qwen35` | llama.cpp `llama-server` b13728 | Qwen3.5-0.8B Q4_K_M (532 MB) | `-t 2 -tb 2 -b 512 -ub 512 -np N -c (prompt + 128·N) --kv-unified --cache-ram 128 --load-mode mmap+mlock --no-repack --cache-type-k q8_0 --cache-type-v q8_0 --metrics` | 2 CPUs, 1 GiB (the pod) |
| `llamacpp-qwen35-free` | same | same | `--load-mode none --repack --cache-ram 1024`, otherwise as above | 2 CPUs, 3 GiB |
| `llamacpp-qwen06` | same | Qwen3-0.6B Q4_K_M (484 MB, the production file) | as the pod series, capacity pool 4,096 tokens | 2 CPUs, 1 GiB |
| `llamacpp-qwen06-free` | same | same | as the free series | 2 CPUs, 3 GiB |
| `vllm-qwen06` | vLLM 0.36.0 CPU (`vllm/vllm-openai-cpu:v0.36.0-arm64`) | Qwen3-0.6B FP16 safetensors | `VLLM_CPU_KVCACHE_SPACE=1 VLLM_CPU_OMP_THREADS_BIND=0-1`, `--dtype float16 --max-model-len (prompt + 128) --max-num-seqs N --enable-prefix-caching` | 2 CPUs, 6 GiB |
| `slm-qwen35-scalar` | this engine, scalar kernels, through `benchmark/server` (an adapter that gives `AsyncLLM` the same streaming chat API, `/health` and `/metrics`; the library stays serverless) | Qwen3.5-0.8B Q4_K_M (532 MB) | `--threads 2 --max-model-len (prompt + 128) --max-num-seqs N --prefix-caching true --kernels scalar`; the engine reads the cgroup's memory limit and sizes its pool from it | 2 CPUs, 1 GiB (the pod) |
| `slm-qwen35-x86-q4` | slm-engine, AVX2, Q4 default and VPS profile | Qwen3.5-0.8B Q4_K_M | `--kv-cache-dtype q4` | 2 CPUs, 1 GiB |
| `slm-qwen35-x86` | slm-engine, AVX2, parity control | Same weights | `--kv-cache-dtype f16` | 2 CPUs, 1 GiB |

On the Mac, the native scalar image and the `linux/amd64` image have separate tags. Use `slm-qwen35-x86` and `llamacpp-qwen35-x86` for the two-CPU comparison. The `slm-qwen35-x86-default` control runs with ten CPUs and no container memory cap. The adapter sizes the engine from the cgroup memory limit when available and falls back to a 1 GiB engine budget when the container is uncapped. The scalar and uncapped default profiles also use Q4. The named x86 control keeps F16 for historical comparisons. The adapter checks `--kernels` against the implementation selected at runtime. On a native AVX2 host use the x86 key. Plots still recognize the historical `slm-qwen35` key.

The pod series is what the pod gets; the free series lifts the memory cap so llama.cpp's compute speed can be read without it. vLLM cannot fit the pod (about 5 GiB anonymous for this model), so it has its own limit. Production's settings (2 threads, context 2,048, batch 512, concurrency 1, mmap with mlock) are mirrored by the thread count, batch size and mapped-and-locked weights.

### Workload

| Axis | Values |
|---|---|
| Prompt length | 256, 1,024 or 2,048 tokens of fixed prose (the model's tokenizer cut the text to exactly that many tokens), about 20 tokens of unique suffix per request, the chat template's own tokens on top |
| Prefix caching | on for every server. Within one server start the requests of the first wave are cold (nothing to reuse yet) and those of the later waves are warm |
| Concurrency | 1, 2 or 4 requests in flight (llama.cpp slots, vLLM `--max-num-seqs`) |
| Output | 64 tokens per request, `ignore_eos`, temperature 0 |
| Repetition | llama.cpp: 2 fresh starts per cell; vLLM: 1 (its start takes about 50 s); 3 waves per start |
| Side cells | caching off against a cold request (1,024 tokens, 1 slot); cache capacity (K = 2, 4, 8 distinct 1,024-token prompts asked twice); key/value cache type f16, q8_0, q4_0 (2,048 tokens, 1 slot); ubatch 512, 128, 64 (1,024 tokens, 1 slot) |

### Protocol

Each scenario drops the Docker VM's page cache, starts a fresh container, waits for `/health`, samples the container's cgroup (`memory.current`, `memory.stat` anon and file, `cpu.stat usage_usec`) four times a second from a loop inside the container, runs the waves, scrapes `/metrics` after each wave, and stops the container. The server's whole log, the final `/metrics` text and the samples are kept per scenario.

### Definitions

| Metric | Definition (vLLM `bench serve`) |
|---|---|
| TTFT | request sent to the first streamed text piece (answer or reasoning) |
| TPOT | (end-to-end − TTFT) / (output tokens − 1) |
| ITL | gaps between later pieces |
| E2EL | request sent to the last piece |
| Output tokens per second, per request | 1,000 / TPOT |
| Total output tokens per second | output tokens of the scenario over its request window |
| Cores used | Δ `cpu.stat usage_usec` over the request window / its wall time (2.0 = the whole quota) |
| Memory after load, peak | cgroup `memory.current` right after `/health`, and the larger of the sampled maximum and `memory.peak` |
| Load | container start to `/health` |

### Chat formatting

The speed harness sends the same message text and `chat_template_kwargs: {"enable_thinking": false}` to slm-engine, llama.cpp and vLLM. Each server applies its model's chat template. The Rust adapter uses MiniJinja to compile `tokenizer.chat_template` once at startup. It renders each text conversation before admission, just as vLLM renders the conversation before handing it to the engine. The library receives a raw prompt and has no template dependency. A template rejection returns HTTP 400 and leaves the inference queue untouched. The adapter streams the generated text without a separate reasoning parser.

New `scenarios.jsonl` entries and summaries record the thinking setting. Older runs are retained as measured speed baselines. Their prompt framing varied across servers, including a hand-written ChatML prefix for the Rust adapter. Check actual input token counts before comparing them with a new run. Prefix lengths describe the source text, while request counts include the template and suffix.

The adapter includes the cache format in its startup line and reports reused tokens in `usage.prompt_tokens_details.cached_tokens`. The report shows median TTFT and mean reused tokens per request for each wave in `summary.md` and `waves.csv`. Wave 1 is cold, wave 2 is the first chance to reuse a prefix, and wave 3 can use a learned junction. The engine can stop once before the last 128 prompt tokens to leave an earlier recurrent checkpoint for wave 2. It needs an aligned prefix of at least 128 tokens, spare state pages and a matching prefix. A miss is still possible. Missing counters appear as unknown.

Cache reuse is read from the servers: llama.cpp reports `timings.cache_n` and `prompt_n` per request (tokens reused, tokens read again); vLLM reports `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total`, read per wave. A client never guesses.

## Results

Run `20261231T120228` (Mac M4, Docker VM, 2 CPUs): 113 server starts, 726 requests. The full tables are in `results/20261231T120228/summary.md`, the raw records beside them. The graphs in `results/20261231T120228/graphs/` put every server in one figure: `ttft.png`, `tpot.png` and `e2el.png` show cold (top) and warm (bottom) requests at 1, 2 and 4 slots against prompt length, `memory.png` peak and after-load memory against slots, `reuse.png` the share of a warm request's prompt that was reused. Medians over the starts of a cell.

### Qwen3.5-0.8B on llama.cpp: the pod's limit against no limit

| Prompt | Mode | TTFT cold (s) | TTFT warm (s) | Reused (warm) | TPOT, 1 slot (ms) | TPOT, 4 slots (ms) | Total out tok/s, 1 → 4 slots | Peak cgroup memory, 1 / 4 slots |
|---|---|---|---|---|---|---|---|---|
| 288 | pod, 1 GiB | 2.45 | 2.77 | 0% | 21 | 83 | 22 → 42 | 762 / 1,024 MiB (at the limit) |
| 288 | free, 3 GiB | 1.30 | 1.59 | 0% | 16 | 39 | 32 → 79 | 1,459 / 1,915 MiB |
| 1,056 | pod | 10.7 | 5.2 | 52% | 23 | killed | 14 → – | 797 MiB / killed |
| 1,056 | free | 5.7 | 3.0 | 52% | 21 | 43 | 20 → 59 | 1,496 / 2,131 MiB |
| 2,080 | pod | 20.4 | 5.3 | 75% | 24 | killed | 13 → – | 817 MiB / killed |
| 2,080 | free | 11.6 | 3.2 | 75% | 23 | 51 | 19 → 52 | 1,501 / 2,186 MiB |

- Under the pod's limit llama.cpp serves one or two requests; the third or fourth slot is killed for memory in every weights mode (about 85 MiB per active slot beyond the context buffers).
- Weight repacking (`--repack`, the default) doubles prompt reading (5.7 s against 10.7 s cold on 1,056 tokens) and shortens a token by about a sixth (19 against 22 ms), but holds a second copy of the weights: the pod mode maps and locks the file without repack.
- Warm requests reuse only up to the last 512-token ubatch boundary: nothing below 512 prompt tokens, 52% at 1,056, 75% at 2,080. Lowering `-ub` to 64 brings the warm TTFT on 1,056 tokens from 5.2 s to 0.76 s at the same cold speed (10.4 s).

### Qwen3-0.6B on both frameworks

| Server | TTFT cold (s), 1,056 / 2,058 tokens | TTFT warm (s) | Reused (warm) | TPOT, 1 slot (ms) | TPOT, 4 slots (ms) | Total out tok/s, 1 → 4 slots | Memory |
|---|---|---|---|---|---|---|---|
| llama.cpp pod, 1 GiB | 8.4 / 18.4 | 0.55 / 0.80 | 98–99% | 30–41 | 96–141 | 26–35 → 35–51 | 620–918 MiB peak, fits |
| llama.cpp free, 3 GiB | 5.6 / 13.0 | 0.45 / 0.77 | 98–99% | 26–39 | 80–119 | 27–40 → 42–65 | 1,099–1,990 MiB peak |
| vLLM CPU, 6 GiB | 6.7 / 14.2 | 1.40 / 1.54 | 86–93% | 60–66 | 91–122 | 16–17 → 29–36 | about 5.0 GiB anonymous, 50–57 s to load |

- On the same model, llama.cpp without the memory limit reads a prompt 1.1 to 1.2 times faster than vLLM (185 against 156 tokens/s cold at 1,050 tokens; 159 against 145 at 2,050) and under the pod's limit (no repack) 0.8 times as fast (124 and 112). It generates about twice as fast in both modes: 26–41 ms a token against vLLM's 60–66 with one slot.
- vLLM reuses whole 16-token blocks, so a warm request reads about 140 tokens where llama.cpp's hybrid model re-reads 512; on this attention-only model llama.cpp is token-exact (0.55 s).
- Total generation over four slots: llama.cpp 35–65 tokens/s, vLLM 29–36; a slot's own speed falls about four times on both, so batching buys throughput, not speed per request (requirement 5).

### slm-engine, scalar kernels, under the pod's limits (2026-12-31, Phase 3 state, 2 threads)

| Prompt | Slots | TTFT cold (s) | TTFT warm (s) | Reused (warm) | TPOT (ms) | E2E cold (s) | Peak cgroup memory |
|---|---|---|---|---|---|---|---|
| 286 | 1 | 32.2 | 17.4 | 45% | 215–225 | 45.7 | 935 MiB |
| 286 | 2 | 52.6 | 5.9 | 90% | 516–584 | 89.4 | 937 MiB |
| 1,054 | 1 | 240 | 198 | 49% | 612–725 | 279 | 951 MiB |
| 1,054 | 2 | 295 | 189 | 49% | 786–1,361 | 381 | 790 MiB |
| 1,054, caching off | 1 | 300 | – | – | 638 | – | 291 MiB |

Engine accounting under the 1 GiB limit: weights 497 MiB, cache pool 314 MiB (1,676 blocks of 192 KiB), step buffers 46 MiB. Peak RSS natively with four concurrent ~2,000-token distinct prompts: 934 MiB. The footprint is bounded by the pool: it reaches the pool's size over a run with prefix caching on (freed blocks stay resident, as with any preallocated pool) and stays small with caching off. About 90 MiB remain below the limit; the Python binding and allocator growth are the risks, `memory_utilization` the knob.

Reuse works as designed: the first request reads the prompt, the second materializes the shared state at the junction (here it reads the prompt again), the third resumes from it (286 tokens: 5.9 s with 90% reused; 1,054 tokens: the second pass still reads most of it). llama.cpp on the same model reuses from the second request; vLLM too.

Speed is Phase 5's gap: on the same model and limit, llama.cpp's pod mode reads 99 tokens/s and generates in 23 ms a token; the scalar engine reads 4 to 9 tokens/s and generates in 215 ms at a 286-token context, rising to 612 ms at 1,054 because every token walks the whole context in the scalar kernels. Another session's containers ran in the same Docker VM during this run, which can only have slowed it further.

### Reuse, capacity, key/value type, control

| Question | Result |
|---|---|
| How far does llama.cpp reuse a cached prompt? | Up to the last recurrent-state checkpoint at a ubatch boundary: 512 of 1,056 tokens re-read at `-ub 512`, 132 at 128, 68 at 64, with cold prefill unchanged (102–104 tokens/s). On Qwen3-0.6B 23 tokens (the suffix) at every ubatch |
| How many distinct 1,024-token prompts stay cached? | vLLM: all 8 (86–87% reused on the second pass). llama.cpp with a 1 GiB idle cache (`--cache-ram 1024`): all 8 on Qwen3-0.6B (98%), all 8 on Qwen3.5 at its 512-token boundary (51%). llama.cpp with the pod's 128 MiB idle cache: two prompts on Qwen3-0.6B, none on Qwen3.5 |
| Does a quantized key/value cache change the answer? | Same prompts, greedy, 64 tokens: Qwen3.5 q8_0 identical to f16 (3 of 3), q4_0 different (0 of 3); Qwen3-0.6B both different (0 of 3). Memory on a 2,048-token prompt, one slot: Qwen3.5 826 → 814 → 810 MiB (f16 → q8_0 → q4_0), Qwen3-0.6B 885 → 767 → 708 MiB |
| Is a cold request the same as caching off? | Within 5% on every server (TTFT 10.3 against 10.7 s, 5.8 against 5.7, 8.7 against 8.4, 5.7 against 5.6, vLLM 6.7 against 6.7) |
| llama.cpp weights modes, 1,056 tokens, one slot | `none` with repack: cold 5.2 s, 19 ms a token, the container pinned at the 1 GiB limit; `mmap` with repack: 5.2 s, 19 ms, pinned; `mmap+mlock` without repack: 10.4 s, 22 ms, 720 MiB after load. Qwen3-0.6B: 5.6 s and 27 ms with repack, 8.5 s and 28 ms without |

## Confounds

| Confound | Effect |
|---|---|
| Apple M4 (arm64, NEON) against the VPS node (AMD EPYC Genoa, AVX2 and FMA, 3 cores shared with the pod) | Absolute speeds do not transfer. Issue #22 measured llama.cpp on Qwen3-0.6B under the pod's limits on the node at 34 tokens/s reading a prompt and 4 to 7.6 tokens/s generating; `llamacpp-qwen06` here reads at 112–124 tokens/s and generates at 24–33, about 3.5 times faster on both. The node also re-read the model file from disk under its limit (issue #22: 10.4 GB for 192 tokens), which the Docker VM's disk hides even under the same 1 GiB cgroup limit |
| Weights | llama.cpp serves Q4_K_M; vLLM serves FP16 (its GGUF path needs Triton). The llama.cpp `-free` series still serves Q4_K_M, so the vLLM comparison is "quantized against unquantized", not engine against engine alone |
| Models | vLLM runs Qwen3-0.6B (its CPU backend does not list Qwen3.5); `llamacpp-qwen06` is the same-model control, `llamacpp-qwen35` the target model's reference |
| Memory limit | The pod series runs at 1 GiB and is killed where the pod would be; the free series and vLLM run at lifted limits |
| Disk | Each start reads the model from the Docker VM's disk; the VPS reads from its SSD while the production pod competes for the same memory |
| Production server | It is llama-cpp-python in process with concurrency 1, not `llama-server`; the one-slot cells are its closest mirror |

## Files

`bench/runner.py` Docker and the cgroup sampler; `bench/servers.py` the servers and their launch lines (a new server is one entry there); `bench/prompts.py` the fixed prompts; `bench/workload.py` the streaming client and `/metrics` counters; `bench/scenario.py` the protocol; `bench/run.py` the matrix and the results directory; `bench/plot.py` the graphs (`LABELS` and `COLORS` name the servers; unknown keys get a color automatically); `bench/report.py` the tables; `bench/mlflow_log.py` the MLflow index; `prompts/` the corpus and the prompts.

</details>
