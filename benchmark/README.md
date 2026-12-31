# llama.cpp and vLLM (CPU) serving small models under the model server pod's limits

Benchmarks of the two existing CPU servers on the model this engine targets (Qwen3.5-0.8B) and on the model in production (Qwen3-0.6B), at the pod's limits, as the reference for Phase 5 and as a complement to slm-server issues #19, #20 and #22. Each framework runs with its best memory settings found by probing (quantized key/value cache, shared key/value pool, smallest weights copy), at three prompt lengths, with prefix caching on, and at 1, 2 and 4 concurrent requests.

## How to run (Mac, Docker Desktop)

```bash
cd benchmark
uv sync
uv run slm-bench prepare            # model files into the Docker volume (Qwen3.5-0.8B and Qwen3-0.6B Q4_K_M GGUF)
uv run slm-bench prepare --safetensors   # Qwen3-0.6B safetensors, for vLLM
uv run slm-bench corpus && uv run slm-bench prompts   # once: corpus and prompts cut to exact token counts
uv run slm-bench run --servers llamacpp-qwen35,llamacpp-qwen35-free,llamacpp-qwen06,llamacpp-qwen06-free,vllm-qwen06 --reps 2 --sweeps
uv run slm-bench report results/<run id>
uv run slm-bench mlflow results/<run id>     # browsable index: uv run mlflow ui --backend-store-uri results/<run id>/mlruns
```

`pilot --server <key> [--length L --conc N]` runs one cell; `fit` compares llama.cpp's ways of holding the weights; `VPS.md` has the commands for the production node.

## Method

### Servers

| Key | Server | Weights | Launch (beyond defaults) | Limit |
|---|---|---|---|---|
| `llamacpp-qwen35` | llama.cpp `llama-server` b13728 | Qwen3.5-0.8B Q4_K_M (532 MB) | `-t 2 -tb 2 -b 512 -ub 512 -np N -c (prompt + 128·N) --kv-unified --cache-ram 128 --load-mode mmap+mlock --no-repack --cache-type-k q8_0 --cache-type-v q8_0 --metrics` | 2 CPUs, 1 GiB (the pod) |
| `llamacpp-qwen35-free` | same | same | `--load-mode none --repack --cache-ram 1024`, otherwise as above | 2 CPUs, 3 GiB |
| `llamacpp-qwen06` | same | Qwen3-0.6B Q4_K_M (484 MB, the production file) | as the pod series, capacity pool 4,096 tokens | 2 CPUs, 1 GiB |
| `llamacpp-qwen06-free` | same | same | as the free series | 2 CPUs, 3 GiB |
| `vllm-qwen06` | vLLM 0.36.0 CPU (`vllm/vllm-openai-cpu:v0.36.0-arm64`) | Qwen3-0.6B FP16 safetensors | `VLLM_CPU_KVCACHE_SPACE=1 VLLM_CPU_OMP_THREADS_BIND=0-1`, `--dtype float16 --max-model-len (prompt + 128) --max-num-seqs N --enable-prefix-caching` | 2 CPUs, 6 GiB |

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

Cache reuse is read from the servers: llama.cpp reports `timings.cache_n` and `prompt_n` per request (tokens reused, tokens read again); vLLM reports `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total`, read per wave. A client never guesses.

## Results

`results/<run id>/summary.md` holds the tables and `results/<run id>/graphs/` the plots (every dot is one request: hollow cold, filled warm). `requests.jsonl` and `scenarios.jsonl` are the raw records; `bench_serve/` has one `vllm bench serve`-shaped JSON per scenario.

### Findings from the probes (2026-12-31, Mac, Docker VM)

| Probe | Result |
|---|---|
| llama.cpp weights in memory (Qwen3.5-0.8B Q4_K_M, cold cache, 1 slot) | This build repacks the weights for the CPU kernels at load: a 495 MiB anonymous copy beside the 497 MiB mapped file. `mmap+mlock` with repack peaks at 1.19 GiB and is killed under 1 GiB. Without repack (`--no-repack`): 729 MiB after load, 804 MiB peak, 9.4 s cold TTFT on 1,056 tokens against 5.3 s with repack; 21 ms against 18 ms per token |
| llama.cpp prompt reuse | Reuse stops at the last recurrent-state checkpoint, which sits at ubatch boundaries: with the default `-ub 512` a warm 1,051-token request reads 512 tokens again; ubatch 64 reads 68, ubatch 32 reads 36, and cold prefill drops from 78 to 53 tokens/s. Requests in flight share a prefix token by token when `--kv-unified` is on |
| llama.cpp memory per active slot | About 85 MiB per concurrently served slot beyond the reported context buffers, the same with every cache type, ubatch and weights mode; four slots exceed 1 GiB on Qwen3.5 in every mode |
| vLLM GGUF on CPU | `vllm-gguf-plugin` installs but cannot load: `ModuleNotFoundError: No module named 'triton'` |
| vLLM memory | Weights 2.2 GiB (FP16), key/value space 1 GiB (the minimum; 9,344 tokens), about 5 GiB anonymous in total; the worker is killed under a 4 GiB limit during warm-up. `--enforce-eager` starts in 19 s instead of 47 and saves about 250 MiB, at 15% slower generation |
| vLLM reuse | 896 of 1,041 tokens reused on a warm request (whole 16-token blocks); llama.cpp reused 544 at the same length |

The matrix results are in the run's `summary.md`.

## Confounds

| Confound | Effect |
|---|---|
| Apple M4 (arm64, NEON) against the VPS node (AMD EPYC Genoa, AVX2 and FMA, 3 cores shared with the pod) | Absolute speeds do not transfer. Issue #22's numbers (34 tokens/s reading a prompt, 4 to 7.6 tokens/s generating with Qwen3-0.6B under the pod's limits) give the scale: `llamacpp-qwen06` on the Mac is several times faster |
| Weights | llama.cpp serves Q4_K_M; vLLM serves FP16 (its GGUF path needs Triton). The llama.cpp `-free` series still serves Q4_K_M, so the vLLM comparison is "quantized against unquantized", not engine against engine alone |
| Models | vLLM runs Qwen3-0.6B (its CPU backend does not list Qwen3.5); `llamacpp-qwen06` is the same-model control, `llamacpp-qwen35` the target model's reference |
| Memory limit | The pod series runs at 1 GiB and is killed where the pod would be; the free series and vLLM run at lifted limits |
| Disk | Each start reads the model from the Docker VM's disk; the VPS reads from its SSD while the production pod competes for the same memory |
| Production server | It is llama-cpp-python in process with concurrency 1, not `llama-server`; the one-slot cells are its closest mirror |

## Files

`bench/runner.py` Docker and the cgroup sampler; `bench/servers.py` the servers and their launch lines; `bench/prompts.py` the fixed prompts; `bench/workload.py` the streaming client and `/metrics` counters; `bench/scenario.py` the protocol; `bench/run.py` the matrix and the results directory; `bench/report.py` tables and plots; `bench/mlflow_log.py` the MLflow index; `prompts/` the corpus and the prompts.
