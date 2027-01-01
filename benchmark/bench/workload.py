"""Prompts go in and per-request timing records come out; the servers' own counters give the cache reuse.

Definitions follow vLLM's `bench serve`: time to first token (TTFT) is the wait for the first streamed text piece,
inter-token latency (ITL) the gaps between later pieces, time per output token (TPOT) = (end-to-end − TTFT) /
(output tokens − 1), and end-to-end latency (E2EL) the whole request. Output length is fixed with `ignore_eos`.
"""

from __future__ import annotations

import asyncio
import json
import time

import httpx
from prometheus_client.parser import text_string_to_metric_families

from .servers import COUNTERS

# Use the model template and the same reasoning policy on each Qwen server.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def scrape(base: str) -> dict[str, float]:
    """Every counter and gauge of the server's /metrics, summed over labels; histogram sums and counts stay separate."""
    text = httpx.get(f"{base}/metrics", timeout=60).text
    out: dict[str, float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name.endswith("_bucket") or sample.name.endswith("_created"):
                continue
            out[sample.name] = out.get(sample.name, 0.0) + sample.value
    return out


def counters(framework: str, before: dict, after: dict) -> dict[str, float]:
    out = {}
    for key, name in COUNTERS[framework].items():
        if name in after:
            out[key] = after.get(name, 0.0) - before.get(name, 0.0)
    return out


async def chat(client: httpx.AsyncClient, base: str, model: str, framework: str, content: str, *, cache_prompt: bool, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    if framework == "llamacpp":
        body["cache_prompt"] = cache_prompt
    started = time.time()
    t0 = time.perf_counter()
    ttft = None
    last = None
    itl: list[float] = []
    text = ""
    reasoning = ""
    usage = None
    timings = None
    async with client.stream("POST", f"{base}/v1/chat/completions", json=body) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {(await response.aread())[:500]}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            usage = obj.get("usage") or usage
            timings = obj.get("timings") or timings
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if not piece:
                    continue
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                else:
                    itl.append(now - last)
                last = now
                if delta.get("reasoning_content"):
                    reasoning += piece
                else:
                    text += piece
    e2el = time.perf_counter() - t0
    if ttft is None:
        raise RuntimeError(f"no text was streamed: usage={usage} timings={timings}")
    record = {
        "ttft_ms": ttft * 1e3,
        "e2el_ms": e2el * 1e3,
        "itl_ms": [gap * 1e3 for gap in itl],
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "output_tokens": (usage or {}).get("completion_tokens"),
        "generated": text,
        "reasoning": reasoning,
        "t_start": started,
    }
    if record["output_tokens"] is None:
        record["output_tokens"] = len(itl) + 1
    if timings and "prompt_n" in timings:
        record["prompt_evaluated"] = timings["prompt_n"]
        record["prompt_cached"] = timings.get("cache_n")
    elif framework == "slm" and record["prompt_tokens"] is not None:
        cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is not None:
            record["prompt_cached"] = cached
            record["prompt_evaluated"] = record["prompt_tokens"] - cached
    return record
