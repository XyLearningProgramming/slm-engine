"""The servers under test: how each is launched under the pod's limits and which of its counters name cache reuse.

llama.cpp mirrors the production server's settings (2 threads, batch of 512, memory locked) and takes the smallest
key/value cache it supports on the CPU (q8_0). vLLM runs its CPU build with 2 threads bound and the smallest
key/value space it accepts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

LLAMA_CPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server"
SLM_IMAGE = "slm-bench/slm-engine:phase5"  # built from this worktree for linux/amd64: slm-bench build
VLLM_IMAGE = "vllm/vllm-openai-cpu:{tag}-arm64"
THREADS = 2
CTX_PER_SEQ = 2304  # the default context per sequence when a workload does not size it
PRIVATE = 128  # a request's own context beyond the shared prefix: its suffix, the chat template and 64 output tokens


@dataclass(frozen=True)
class Server:
    key: str
    framework: str
    image: str
    port: int
    model: str
    model_name: str
    ctx: int = CTX_PER_SEQ
    kv: str = "q8_0"
    load_mode: str = "mmap+mlock"
    repack: bool = False
    ubatch: int = 512
    cache_ram_mib: int = 128
    capacity_ctx: int = 8192
    kernels: str = "scalar"
    dtype: str = "float16"
    batched_tokens: int | None = None
    eager: bool = False
    kv_space_gib: str = "1"
    memory: str | None = "1g"
    shm: str | None = None
    platform: str | None = None
    threads: int | None = THREADS
    cpus: int | None = None
    tags: dict = field(default_factory=dict)

    def command(self, conc: int, cache: bool = True, ctx: int | None = None) -> list[str]:
        """The launch line; `ctx` is the whole key/value pool in tokens, sized to the workload when given."""
        ctx = ctx or self.ctx
        if self.framework == "slm":
            # The engine reads the cgroup's memory limit itself and sizes its pool from it; the context per
            # sequence and the slot count come from the cell (the harness's ctx is the shared pool, so subtract
            # the other slots' private parts).
            per_sequence = ctx - (conc - 1) * PRIVATE
            return [
                "--model", f"/models/{self.model}", "--port", str(self.port),
                *(["--threads", str(self.threads)] if self.threads is not None else []),
                "--max-model-len", str(per_sequence), "--max-num-seqs", str(conc),
                *(["--prefix-caching", "true"] if cache else ["--prefix-caching", "false"]),
                "--kernels", self.kernels, "--kv-cache-dtype", self.kv,
            ]
        if self.framework == "llamacpp":
            return [
                "-m", f"/models/{self.model}", "--host", "0.0.0.0", "--port", str(self.port),
                "-t", str(THREADS), "-tb", str(THREADS), "-b", "512", "-ub", str(self.ubatch),
                "-np", str(conc), "-c", str(ctx), "--kv-unified", f"--cache-ram", str(self.cache_ram_mib),
                "--load-mode", self.load_mode,
                "--repack" if self.repack else "--no-repack", "--metrics",
                "--cache-type-k", self.kv, "--cache-type-v", self.kv,
            ]
        return [
            f"/models/{self.model}", "--host", "0.0.0.0", "--port", str(self.port), "--dtype", self.dtype,
            "--max-model-len", str(ctx), "--max-num-seqs", str(conc),
            "--enable-prefix-caching" if cache else "--no-enable-prefix-caching",
            *(["--max-num-batched-tokens", str(self.batched_tokens)] if self.batched_tokens else []),
            *(["--enforce-eager"] if self.eager else []),
            "--disable-log-requests",
        ]

    def env(self) -> dict[str, str]:
        if self.framework == "vllm":
            return {
                "VLLM_CPU_KVCACHE_SPACE": self.kv_space_gib,
                "VLLM_CPU_OMP_THREADS_BIND": f"0-{THREADS - 1}",
                "OMP_NUM_THREADS": str(THREADS),
            }
        return {}


COUNTERS = {
    "llamacpp": {
        "prompt_tokens": "llamacpp:prompt_tokens_total",
        "out_tokens": "llamacpp:tokens_predicted_total",
        "prompt_seconds": "llamacpp:prompt_seconds_total",
        "out_seconds": "llamacpp:tokens_predicted_seconds_total",
        "kv_usage": "llamacpp:kv_cache_usage_ratio",
    },
    "slm": {
        "prompt_tokens": "slm_bench_prompt_tokens_total",
        "out_tokens": "slm_bench_output_tokens_total",
        "hits": "slm_bench_cached_tokens_total",
        "queries": "slm_bench_prompt_tokens_total",
    },
    "vllm": {
        "prompt_tokens": "vllm:prompt_tokens_total",
        "out_tokens": "vllm:generation_tokens_total",
        "hits": "vllm:prefix_cache_hits_total",
        "queries": "vllm:prefix_cache_queries_total",
        "kv_usage": "vllm:kv_cache_usage_perc",
    },
}


def servers(vllm_tag: str) -> dict[str, Server]:
    """Two series per model: the pod's limit with the smallest footprint, and a lifted limit with the fastest mode.

    Both series use llama.cpp's unified key/value pool with prompt sharing between slots. The pod series caps the
    idle-prompt cache at 128 MiB, because its default of 8 GiB would be a kill under the limit, not an eviction."""
    llama = {"framework": "llamacpp", "image": LLAMA_CPP_IMAGE, "port": 8081, "model_name": "bench", "kv": "q8_0"}
    pod = {"load_mode": "mmap+mlock", "repack": False, "cache_ram_mib": 128, "memory": "1g"}
    free = {"load_mode": "none", "repack": True, "cache_ram_mib": 1024, "memory": "3g"}
    out = {}
    for short, model, capacity_ctx in (("qwen35", "Qwen3.5-0.8B-Q4_K_M.gguf", 8192), ("qwen06", "Qwen3-0.6B-Q4_K_M.gguf", 4096)):
        weights = {"weights": "Q4_K_M"}
        pod.update(capacity_ctx=capacity_ctx, tags={"series": "pod", **weights})
        free.update(capacity_ctx=capacity_ctx, tags={"series": "free", **weights})
        out[f"llamacpp-{short}"] = Server(key=f"llamacpp-{short}", model=model, **{**llama, **pod})
        out[f"llamacpp-{short}-free"] = Server(key=f"llamacpp-{short}-free", model=model, **{**llama, **free})
    # The fairness control: llama.cpp's own AVX2 build under the same Rosetta translation the engine's
    # x86_64 image runs under, so the gate's ratios are like for like.
    out["llamacpp-qwen35-x86"] = replace(out["llamacpp-qwen35"], key="llamacpp-qwen35-x86", platform="linux/amd64", port=8082)
    # Separate tags keep the native scalar image on the Mac distinct from the amd64 build.
    out["slm-qwen35-scalar"] = Server(
        key="slm-qwen35-scalar", framework="slm", kv="f16", image="slm-bench/slm-engine:scalar", port=8091, model="Qwen3.5-0.8B-Q4_K_M.gguf", model_name="bench",
        memory="1g", kernels="scalar", tags={"series": "pod", "weights": "Q4_K_M", "kernels": "scalar"},
    )
    # The engine's fast kernels are x86_64 only, so it runs as a linux/amd64 image under Rosetta; the second
    # server leaves everything at the engine's defaults: its own thread count (the cgroup's CPU quota) and no
    # memory limit, with every CPU of this Mac.
    out["slm-qwen35-x86"] = Server(
        key="slm-qwen35-x86", framework="slm", kv="f16", image=SLM_IMAGE, platform="linux/amd64", port=8092,
        model="Qwen3.5-0.8B-Q4_K_M.gguf", model_name="bench", memory="1g",
        kernels="avx2", tags={"series": "pod", "weights": "Q4_K_M", "kernels": "avx2"},
    )
    out["slm-qwen35-x86-q4"] = replace(
        out["slm-qwen35-x86"], key="slm-qwen35-x86-q4", port=8094, kv="q4",
    )
    out["slm-qwen35-x86-default"] = Server(
        key="slm-qwen35-x86-default", framework="slm", kv="f16", image=SLM_IMAGE, platform="linux/amd64", port=8093,
        model="Qwen3.5-0.8B-Q4_K_M.gguf", model_name="bench", memory=None, threads=None, cpus=10,
        kernels="avx2", tags={"series": "default", "weights": "Q4_K_M", "kernels": "avx2"},
    )
    out["vllm-qwen06"] = Server(
        key="vllm-qwen06", framework="vllm", image=VLLM_IMAGE.format(tag=vllm_tag), port=8001,
        model="Qwen3-0.6B", model_name="/models/Qwen3-0.6B", memory="6g", shm="2g",
        tags={"series": "free", "weights": "safetensors"},
    )
    return out
