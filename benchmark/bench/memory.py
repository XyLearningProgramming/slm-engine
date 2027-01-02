"""Resident pages and the separate model buffer budget for the pinned Qwen3.5-0.8B run."""

import json
import re
import time
from pathlib import Path

import httpx

from .scenario import wait_healthy
from .workload import chat, scrape


def resident(smaps: str, pool_bytes: int) -> dict:
    """Read RSS by mapping. Never infer resident cache from reserved capacity."""
    total = gguf = heap = 0
    pools = []
    for block in re.split(r"(?m)(?=^[0-9a-f]+-[0-9a-f]+ )", smaps):
        if not block:
            continue
        fields = block.splitlines()[0].split()
        sizes = {k: int(v) * 1024 for k, v in re.findall(r"(?m)^(Size|Rss|KernelPageSize):\s+(\d+)", block)}
        rss = sizes["Rss"]
        total += rss
        if fields[-1].endswith(".gguf"):
            gguf += rss
        elif fields[-1] == "[heap]":
            heap += rss
        elif len(fields) == 5 and fields[1] == "rw-p":
            # The zeroed pool is a single large allocation. glibc may round it up by one page.
            if 0 <= sizes["Size"] - pool_bytes <= sizes["KernelPageSize"]:
                pools.append((sizes["Size"], rss))
    if len(pools) != 1 or not gguf:
        raise ValueError("Could not isolate the GGUF and cache mappings in smaps")
    size, pool = pools[0]
    return dict(rss=total, gguf=gguf, pool=pool, pool_mapping_bytes=size,
                heap=heap, other=total - gguf - pool - heap)


def step_buffers(tokens: int, slots: int) -> dict:
    # Float counts from Qwen35::Scratch, AttentionScratch and DeltaNetScratch.
    widths = {
        "Delta net": 6144 + 2 * 2048 + 2 * 16,
        "Attention": 4096 + 2 * 512 + 2048,
        "Feed-forward": 2 * 3584,
        "Hidden states": 3 * 1024,
    }
    sizes = {key: 4 * width * tokens for key, width in widths.items()}
    sizes["Logits"] = 4 * 248320 * slots
    return sizes


async def probe(runner, scenario, prefixes: dict, directory: Path):
    """Use a separate start so reading smaps cannot affect the timing series."""
    server = scenario.server
    name = "slm-bench-avx2-memory"
    base = f"http://127.0.0.1:{server.port}"
    runner.prepare_cache()
    t0 = time.perf_counter()
    runner.start(name, server.image, server.command(1, ctx=scenario.ctx), server.env(), server.port)
    try:
        await wait_healthy(runner, name, base, t0)
        metrics = scrape(base)
        budget = {k: int(metrics[f"slm_bench_{k}_bytes"]) for k in ("model", "cache", "step")}
        tokens = int(re.search(r"step budget (\d+) tokens", runner.logs(name))[1])
        buffers = step_buffers(tokens, 1)
        if sum(buffers.values()) != budget["step"]:
            raise ValueError("The activation breakdown does not match AsyncLLM::memory()")

        def snapshot():
            return resident(runner.exec(name, "cat /proc/1/smaps"), budget["cache"])

        samples = [dict(stage="Ready", **snapshot())]
        async with httpx.AsyncClient(timeout=300) as client:
            for i, wave in enumerate(scenario.plan(prefixes), 1):
                result = await chat(client, base, server.model_name, server.framework, wave[0][1],
                                    cache_prompt=True, max_tokens=scenario.max_tokens)
                counts = {key: result[key] for key in ("prompt_tokens", "prompt_cached", "output_tokens")}
                samples.append(dict(stage=f"After {i}", **counts, **snapshot()))
        report = dict(workload=scenario.id, unit="bytes", limits=runner.cgroup(name), budget=budget,
                      step_tokens=tokens, step_buffers=buffers, snapshots=samples)
        (directory / "memory.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        runner.stop(name)
