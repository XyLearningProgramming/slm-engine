# VPS target

Checked read-only on 2027-01-02 through SSH and K3s. Both nodes expose three x86-64 AMD EPYC Genoa vCPUs and about 2 GiB of RAM. The model pod sees AVX2, FMA and F16C. The VM does not expose AVX-512 or VNNI.

| Workload | CPU request | CPU limit | Memory request | Memory limit |
|---|---:|---:|---:|---:|
| Model server | 50m | 2 | 550 MiB | 1 GiB |
| Chatty | 10m | 200m | 64 MiB | 384 MiB |

The model server's Helm values and live cgroup agree on the 2 CPU and 1 GiB limits. These are the limits used for the [local AVX2 benchmark](README.md). The node shares its CPUs and memory with other workloads. Local timings do not establish VPS performance.

[Issue #10](https://github.com/XyLearningProgramming/slm-engine/issues/10) tracks a future target-node measurement. Record model page-ins, major faults, swap activity, memory peak and time to first token on each request. Use the same GGUF, template and output lengths as the local comparison.

## Differences from the original Mac run

| Item | Mac (archived run) | VPS node |
|---|---|---|
| Images | `ghcr.io/ggml-org/llama.cpp:server` (arm64), `vllm/vllm-openai-cpu:v0.36.0-arm64` | `ghcr.io/ggml-org/llama.cpp:server` (multi-arch), `vllm/vllm-openai-cpu:v0.36.0-x86_64` |
| vLLM CPU requirements | NEON | vLLM's x86 docs recommend `avx512f`; the node has AVX2 and FMA only (#19), which vLLM lists as "limited features". If the image fails with an illegal instruction, build it from `docker/Dockerfile.cpu` in the vLLM source |
| Memory limit of the free series | 3 GiB (vLLM 6 GiB) | the node has 2 GiB in total: the free series and vLLM cannot run there; only the pod series (1 GiB) fits |
| Page cache | dropped in the Docker VM before each start | the production pod shares the node's memory; run while the production server is stopped, or expect its numbers to move |
| Disk | the Docker VM's disk | the node's SSD, the same disk the production pod reads from |

## Commands

The node runs k3s, so Docker may not be installed; `nerdctl` from the containerd that k3s uses can run the same commands if the model volume is replaced by a bind mount of `/mnt/disks/ssd1/slm-data`.

```bash
git clone https://github.com/XyLearningProgramming/slm-engine.git
cd slm-engine/benchmark
uv sync
# Use the pinned GGUF in the same cache that the benchmark reads.
uv run hf download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_K_M.gguf --revision 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
uv run slm-bench prepare
uv run slm-bench build
uv run slm-bench pilot --server slm-qwen35-x86-q4 --length 1024 --conc 1
uv run slm-bench run --servers slm-qwen35-x86-q4,slm-qwen35-x86,llamacpp-qwen35-x86 --reps 1
uv run slm-bench report results/REPLACE_WITH_RUN_ID
```

Read `waves.csv` alongside `summary.md`. Compare fresh, second and third requests separately at 256, 1,024 and 2,048 shared tokens. Check per-token decode time and peak memory under the same limits. Both engine profiles use the same Q4_K_M weights. The VPS profile stores the attention cache in Q4, the control uses F16, and llama.cpp uses Q8_0. Record any difference in prompt token counts between templates.

For the separate production comparison in slm-server issue #22, run `uv run slm-bench run --servers llamacpp-qwen35,llamacpp-qwen06 --reps 1 --sweeps`. The Qwen3-0.6B baseline under the pod's limits measured about 34 tokens/s reading a fresh prompt and 4.0 to 7.6 tokens/s generating.
