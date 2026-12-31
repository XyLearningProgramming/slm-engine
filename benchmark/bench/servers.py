"""The servers under test: how each is launched under the pod's limits and which of its counters name cache reuse.

llama.cpp mirrors the production server's settings (2 threads, batch of 512, memory locked) and takes the smallest
key/value cache it supports on the CPU (q8_0). vLLM runs its CPU build with 2 threads bound and the smallest
key/value space it accepts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

LLAMA_CPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server"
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
    dtype: str = "float16"
    batched_tokens: int | None = None
    eager: bool = False
    kv_space_gib: str = "1"
    memory: str | None = "1g"
    shm: str | None = None
    tags: dict = field(default_factory=dict)

    def command(self, conc: int, cache: bool = True, ctx: int | None = None) -> list[str]:
        """The launch line; `ctx` is the whole key/value pool in tokens, sized to the workload when given."""
        ctx = ctx or self.ctx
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
    out["vllm-qwen06"] = Server(
        key="vllm-qwen06", framework="vllm", image=VLLM_IMAGE.format(tag=vllm_tag), port=8001,
        model="Qwen3-0.6B", model_name="/models/Qwen3-0.6B", memory="6g", shm="2g",
        tags={"series": "free", "weights": "safetensors"},
    )
    return out
