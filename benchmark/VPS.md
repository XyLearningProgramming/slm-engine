# Running the benchmark on the VPS node

Not run yet. These are the commands for the node recorded in slm-server issues #19 and #22 (AMD EPYC Genoa, 3 cores, 2 GiB; pod limits 2 CPUs and 1 GiB; model files under `/mnt/disks/ssd1/slm-data`).

## What changes from the Mac run

| Item | Mac (this run) | VPS node |
|---|---|---|
| Images | `ghcr.io/ggml-org/llama.cpp:server` (arm64), `vllm/vllm-openai-cpu:v0.36.0-arm64` | `ghcr.io/ggml-org/llama.cpp:server` (multi-arch), `vllm/vllm-openai-cpu:v0.36.0-x86_64` |
| vLLM CPU requirements | NEON | vLLM's x86 docs recommend `avx512f`; the node has AVX2 and FMA only (#19), which vLLM lists as "limited features". If the image fails with an illegal instruction, build it from `docker/Dockerfile.cpu` in the vLLM source |
| Memory limit of the free series | 3 GiB (vLLM 6 GiB) | the node has 2 GiB in total: the free series and vLLM cannot run there; only the pod series (1 GiB) fits |
| Page cache | dropped in the Docker VM before each start | the production pod shares the node's memory; run while the production server is stopped, or expect its numbers to move |
| Disk | the Docker VM's disk | the node's SSD, the same disk the production pod reads from |

## Commands

The node runs k3s, so Docker may not be installed; `nerdctl` from the containerd that k3s uses can run the same commands if the model volume is replaced by a bind mount of `/mnt/disks/ssd1/slm-data`.

```bash
git clone -b bench/frameworks git@github.com-personal:XyLearningProgramming/slm-engine.git
cd slm-engine/benchmark
uv sync
# models: the production file is already on the node at /mnt/disks/ssd1/slm-data/Qwen3-0.6B-Q4_K_M.gguf;
# Qwen3.5-0.8B-Q4_K_M.gguf (532 MB, unsloth/Qwen3.5-0.8B-GGUF) must be downloaded there
uv run slm-bench prepare
# the pod series only, one start per cell first:
uv run slm-bench run --servers llamacpp-qwen35,llamacpp-qwen06 --reps 1 --sweeps
uv run slm-bench report results/<run id>
```

Then compare with issue #22: llama.cpp on Qwen3-0.6B under the pod's limits measured about 34 tokens/s reading a new prompt and 4.0 to 7.6 tokens/s generating. The same cell here is `llamacpp-qwen06` (prompt 2,048, one slot, caching on): its cold TTFT and TPOT should land in that range if the harness mirrors the pod.
