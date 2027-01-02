"""One scenario: a fresh server under the pod's limits, its waves of requests, and what the cgroup and the server's
counters say about them.

A fresh start makes wave 1 cold (nothing can be reused yet) and later waves warm. The capacity scenario asks K
distinct prefixes twice and measures the second pass. Memory and CPU come from the container's cgroup files,
sampled by a loop inside the container four times a second.
"""

from __future__ import annotations

import asyncio
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from .prompts import suffix
from .runner import drop_page_cache
from .workload import CHAT_TEMPLATE_KWARGS, chat, counters, scrape


@dataclass
class Scenario:
    server: object
    kind: str  # main | control | capacity | kv
    length: int | None
    conc: int
    cache: bool
    rep: int
    k: int | None = None
    waves: int = 3
    max_tokens: int = 64

    @property
    def ctx(self) -> int:
        """The key/value pool in tokens, sized to the work: the shared prompt and each slot's own part.
        The capacity scenario keeps K distinct prompts, so its pool is the server's capacity pool."""
        from .servers import CTX_PER_SEQ, PRIVATE

        if self.kind == "capacity":
            return self.server.capacity_ctx
        return (self.length or CTX_PER_SEQ - PRIVATE) + PRIVATE * self.conc

    @property
    def id(self) -> str:
        parts = [self.server.key, self.kind]
        if self.length:
            parts.append(f"L{self.length}")
        parts.append(f"c{self.conc}")
        parts.append("cache-on" if self.cache else "cache-off")
        if self.k:
            parts.append(f"k{self.k}")
        if self.kind == "kv":
            parts.append(self.server.kv)
        if self.kind == "ubatch":
            parts.append(f"ub{self.server.ubatch}")
        if self.kind == "main":
            parts.append(f"r{self.rep}")
        return "_".join(parts)

    def plan(self, prefixes: dict) -> list[list[tuple[str, str]]]:
        """The waves of (tag, prompt); a wave's requests run concurrently up to the scenario's concurrency."""
        if self.kind == "capacity":
            found = [
                (f"pass{p}-{i}", prefix + suffix(f"pass{p}-{i}"))
                for p in (1, 2)
                for i, prefix in enumerate(prefixes["capacity"][: self.k])
            ]
            return [found[: self.k], found[self.k :]]
        base = prefixes["lengths"][str(self.length)]
        who = "kv" if self.kind == "kv" else f"r{self.rep}"
        return [
            [(f"w{w}-{i}", base + suffix(f"{who}w{w}-{i}")) for i in range(self.conc)]
            for w in range(1, self.waves + 1)
        ]


def stats(values) -> dict:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


async def wait_healthy(runner, name: str, base: str, t0: float, timeout: float = 300) -> float:
    """Seconds from start to the first healthy answer; a container that exits early ends the wait."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            if httpx.get(f"{base}/health", timeout=5).status_code == 200:
                return time.perf_counter() - t0
        except httpx.HTTPError:
            pass
        if not runner.running(name):
            break
        await asyncio.sleep(0.25)
    log = runner.logs(name)
    raise RuntimeError(f"server not healthy within {timeout:.0f} s; last log lines:\n" + "\n".join(log.splitlines()[-30:]))


def group_of(scenario: Scenario) -> callable:
    if scenario.kind == "capacity":
        return lambda r: f"pass{r['wave']}"
    if not scenario.cache:
        return lambda r: "off"
    return lambda r: "cold" if r["wave"] == 1 else "warm"


def summarize(scenario: Scenario, requests: list[dict], waves: list[dict], samples, limits: dict, final: dict, load_s: float, t_start: float, cpus: int, oom: bool = False) -> dict:
    server = scenario.server
    for r in requests:
        if "error" not in r:
            r["tpot_ms"] = (r["e2el_ms"] - r["ttft_ms"]) / max(r["output_tokens"] - 1, 1)
    ok = [r for r in requests if "error" not in r]
    groups: dict[str, list[dict]] = {}
    for r in ok:
        groups.setdefault(group_of(scenario)(r), []).append(r)
    grouped = {
        g: {
            "ttft_ms": stats([r["ttft_ms"] for r in rs]),
            "tpot_ms": stats([r["tpot_ms"] for r in rs]),
            "e2el_ms": stats([r["e2el_ms"] for r in rs]),
            "itl_ms": stats([x for r in rs for x in r["itl_ms"]]),
            "prompt_tokens": stats([r["prompt_tokens"] for r in rs if r.get("prompt_tokens") is not None]),
            "output_tokens": sum(r["output_tokens"] for r in rs),
        }
        for g, rs in groups.items()
    }
    out_tokens = sum(r["output_tokens"] for r in ok)
    cpu_s = wall = None
    if len(samples) >= 2 and ok:
        # the window is the requests themselves: first send to last answer, read from the samples bracketing it
        first = min(r["t_start"] for r in ok) * 1e9
        last = max((r["t_start"] + r["e2el_ms"] / 1e3) for r in ok) * 1e9
        lo = max((s for s in samples if s.t_ns <= first), key=lambda s: s.t_ns, default=samples[0])
        hi = min((s for s in samples if s.t_ns >= last), key=lambda s: s.t_ns, default=samples[-1])
        wall = (hi.t_ns - lo.t_ns) / 1e9
        cpu_s = (hi.cpu_usec - lo.cpu_usec) / 1e6
    keys = [key for key in (waves[0] if waves else {}) if key not in ("wave", "n", "errors")]
    counter_sum = {key: sum(w.get(key, 0) for w in waves) for key in keys if all(key in w for w in waves)}
    evaluated = [r["prompt_evaluated"] for r in ok if r.get("prompt_evaluated") is not None]
    prompt_total = sum(r.get("prompt_tokens") or 0 for r in ok)
    if evaluated and len(evaluated) == len(ok):
        computed = sum(evaluated)
        source = "usage minus cached_tokens" if server.framework == "slm" else "timings.prompt_n"
    elif server.framework == "slm":
        # The adapter counts the entire prompt, including tokens restored from cache.
        computed = None
        if "hits" in counter_sum and counter_sum.get("prompt_tokens") == prompt_total and len(ok) == len(requests):
            computed = counter_sum["prompt_tokens"] - counter_sum["hits"]
        source = "prompt_tokens_total minus cached_tokens_total delta"
    else:
        computed = counter_sum.get("prompt_tokens")
        source = "prompt_tokens_total delta"
    if computed is None or computed < 0 or (prompt_total and computed > prompt_total):
        computed, source = None, None
    return {
        "id": scenario.id,
        "t_start": t_start,
        "server": server.key,
        "framework": server.framework,
        "model": server.model,
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "image": server.image,
        "flags": server.command(scenario.conc, cache=scenario.cache, ctx=scenario.ctx),
        "ctx": scenario.ctx,
        "env": server.env(),
        "kind": scenario.kind,
        "length": scenario.length,
        "conc": scenario.conc,
        "cache": scenario.cache,
        "kv": server.kv if server.framework in ("llamacpp", "slm") else None,
        "dtype": server.dtype if server.framework == "vllm" else None,
        "k": scenario.k,
        "rep": scenario.rep,
        "max_tokens": scenario.max_tokens,
        "limits": limits,
        "cpus_limit": cpus,
        "oom_killed": oom,
        "load_s": load_s,
        "n_requests": len(requests),
        "errors": sum("error" in r for r in requests),
        "waves": waves,
        "counters": counter_sum,
        "prompt_tokens_total": prompt_total,
        "prompt_evaluated_total": computed,
        "prompt_evaluated_source": source,
        "cache_hit_tokens": counter_sum.get("hits"),
        "cache_query_tokens": counter_sum.get("queries"),
        "output_tokens_total": out_tokens,
        "reused_tokens": prompt_total - computed if prompt_total and computed is not None else None,
        "requests": grouped,
        "cpu_seconds": cpu_s,
        "wall_seconds": wall,
        "cores_used": cpu_s / wall if cpu_s and wall else None,
        "memory": {
            "after_load": samples[0].mem if samples else None,
            "peak_sampled": max((s.mem for s in samples), default=None),
            "peak_cgroup": final.get("memory_peak"),
            "anon_end": samples[-1].anon if samples else None,
            "file_end": samples[-1].file if samples else None,
            "samples": len(samples),
        },
        "out_tokens_per_s_total": out_tokens / wall if wall else None,
        "cpu_seconds_per_out_token": cpu_s / out_tokens if cpu_s and out_tokens else None,
    }


async def measure(runner, scenario: Scenario, prefixes: dict, cpus: int, http_timeout: float = 1800) -> tuple[dict, list[dict], list, str, str]:
    """Starts a fresh server, runs the waves, samples the cgroup, stops the server, and returns everything."""
    server = scenario.server
    name = f"slm-bench-{server.key}"
    base = f"http://127.0.0.1:{server.port}"
    requests: list[dict] = []
    waves: list[dict] = []
    samples = []
    metrics_text = ""
    limits = {}
    t_start = time.time()
    drop_page_cache()
    t0 = time.perf_counter()
    runner.start(name, server.image, server.command(scenario.conc, cache=scenario.cache, ctx=scenario.ctx), server.env(), server.port, shm=server.shm)
    try:
        load_s = await wait_healthy(runner, name, base, t0)
        limits = runner.cgroup(name)
        runner.start_sampler(name)
        await asyncio.sleep(1.0)
        before = scrape(base)
        async with httpx.AsyncClient(timeout=http_timeout) as client:
            for wi, plan in enumerate(scenario.plan(prefixes), start=1):
                sem = asyncio.Semaphore(scenario.conc)

                async def one(tag: str, prompt: str, wi=wi) -> dict:
                    async with sem:
                        try:
                            record = await chat(client, base, server.model_name, server.framework, prompt, cache_prompt=scenario.cache, max_tokens=scenario.max_tokens)
                        except Exception as e:  # noqa: BLE001 - a failed request is a result, not a crash
                            record = {"error": str(e)[:500]}
                        record.update(tag=tag, wave=wi)
                        return record

                records = await asyncio.gather(*(one(tag, prompt) for tag, prompt in plan))
                after = scrape(base)
                waves.append({"wave": wi, "n": len(records), "errors": sum("error" in r for r in records), **counters(server.framework, before, after)})
                requests.extend(records)
                before = after
        await asyncio.sleep(0.5)
        samples = runner.stop_sampler(name)
        final = runner.cgroup(name)
        metrics_text = httpx.get(f"{base}/metrics", timeout=60).text
        log, oom = runner.stop(name)
        record = summarize(scenario, requests, waves, samples, limits, final, load_s, t_start, cpus)
    except Exception as e:  # noqa: BLE001 - a container that dies mid-run is a result too: keep what was measured
        log, oom = runner.stop(name)
        partial = summarize(scenario, requests, waves, samples, limits, {}, None, t_start, cpus, oom) if requests else {}
        record = {**partial, "id": scenario.id, "t_start": t_start, "server": server.key, "framework": server.framework,
                  "kind": scenario.kind, "length": scenario.length, "conc": scenario.conc, "cache": scenario.cache,
                  "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
                  "model": server.model, "flags": server.command(scenario.conc, cache=scenario.cache, ctx=scenario.ctx), "ctx": scenario.ctx, "memory_limit": server.memory,
                  "cpus_limit": cpus, "oom_killed": oom, "error": str(e)[:2000], "n_requests": len(requests),
                  "errors": sum("error" in r for r in requests), "partial": True}
    return record, requests, samples, metrics_text, log


def write_artifacts(directory: Path, record: dict, requests: list[dict], samples, metrics_text: str, log: str):
    directory.mkdir(parents=True, exist_ok=True)
    sid = record["id"]
    (directory / f"{sid}.json").write_text(json.dumps(record, indent=1) + "\n")
    (directory / f"{sid}.requests.json").write_text(json.dumps(requests, indent=1) + "\n")
    with (directory / f"{sid}.samples.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ns", "memory_current", "anon", "file", "cpu_usage_usec"])
        for s in samples:
            w.writerow([s.t_ns, s.mem, s.anon, s.file, s.cpu_usec])
    (directory / f"{sid}.prom").write_text(metrics_text)
    (directory / f"{sid}.log").write_text(log)
