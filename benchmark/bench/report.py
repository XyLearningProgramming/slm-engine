"""Tables, dot plots and a `vllm bench serve`-shaped summary from one results directory.

Every dot in a plot is one request: hollow for a cold request (wave 1 of a fresh server, nothing to reuse yet) and
filled for a warm one. Summaries report medians; the raw per-request values stay in requests.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {
    "llamacpp-qwen35": "llama.cpp · Qwen3.5-0.8B Q4_K_M · 1 GiB",
    "llamacpp-qwen35-free": "llama.cpp · Qwen3.5-0.8B Q4_K_M · 3 GiB",
    "llamacpp-qwen06": "llama.cpp · Qwen3-0.6B Q4_K_M · 1 GiB",
    "llamacpp-qwen06-free": "llama.cpp · Qwen3-0.6B Q4_K_M · 3 GiB",
    "vllm-qwen06": "vLLM 0.36 CPU · Qwen3-0.6B FP16 · 6 GiB",
}
COLORS = {
    "llamacpp-qwen35": "#1f77b4",
    "llamacpp-qwen35-free": "#7fb3d5",
    "llamacpp-qwen06": "#d62728",
    "llamacpp-qwen06-free": "#f5a9a9",
    "vllm-qwen06": "#2ca02c",
}
for _short in ("qwen35", "qwen06"):
    for _variant, _text in (("none", "`none`, repack (one copy)"), ("mmap", "`mmap`, repack (production-like)"), ("mmaplock", "`mmap+mlock`, no repack (smallest)")):
        LABELS[f"llamacpp-{_short}-{_variant}"] = f"llama.cpp {LABELS[f'llamacpp-{_short}'].split(' · ')[1]} · {_text}"
        COLORS[f"llamacpp-{_short}-{_variant}"] = "#999999"
ORDER = list(LABELS)[:5]


def load(run_dir: Path) -> tuple[list[dict], list[dict]]:
    scenarios = [json.loads(line) for line in (run_dir / "scenarios.jsonl").open()]
    requests = [json.loads(line) for line in (run_dir / "requests.jsonl").open()]
    return scenarios, requests


def group_of(scenario: dict, request: dict) -> str:
    if "error" in request:
        return "error"
    if scenario["kind"] == "capacity":
        return f"pass{request['wave']}"
    if not scenario["cache"]:
        return "off"
    return "cold" if request["wave"] == 1 else "warm"


def peak_of(s: dict) -> int | None:
    """The larger of the sampled maximum and the cgroup's own peak; a start that died before sampling has none."""
    m = s.get("memory") or {}
    values = [v for v in (m.get("peak_sampled"), m.get("peak_cgroup")) if isinstance(v, (int, float))]
    return max(values) if values else None


def med(values) -> float | None:
    return float(np.median(values)) if values else None


def fmt(value, digits=2, scale=1.0, unit="") -> str:
    return "–" if value is None else f"{value / scale:.{digits}f}{unit}"


def reused_fraction(scenario: dict, reqs: list[dict], group: str) -> float | None:
    """Tokens not read again, over prompt tokens, for one request group; from the servers' own counters."""
    rs = [r for r in reqs if group_of(scenario, r) == group]
    if not rs:
        return None
    if rs[0].get("prompt_cached") is not None:
        return float(np.median([r["prompt_cached"] / r["prompt_tokens"] for r in rs if r.get("prompt_tokens")]))
    # vLLM counts per wave: the cold group and pass 1 are wave 1, the warm group and pass 2 the later waves
    wave_of = {"cold": (1,), "off": (1,), "pass1": (1,), "warm": (2, 3), "pass2": (2,)}[group]
    waves = [w for w in scenario.get("waves", []) if w["wave"] in wave_of]
    hits = sum(w.get("hits", 0) for w in waves)
    queries = sum(w.get("queries", 0) for w in waves)
    return hits / queries if queries else None


def scenario_requests(scenario: dict, requests: list[dict]) -> list[dict]:
    return [r for r in requests if r["scenario"] == scenario["id"]]


def rows_main(scenarios, requests) -> list[dict]:
    """One row per server × length × concurrency: the median over the scenario starts of that cell."""
    cells: dict[tuple, list[dict]] = {}
    for s in scenarios:
        if s.get("kind") == "main" or s.get("kind") == "control":
            cells.setdefault((s["server"], s.get("kind"), s.get("length"), s["conc"]), []).append(s)
    out = []
    for (server, kind, length, conc), ss in sorted(cells.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][2], kv[0][3])):
        reqs = [r for s in ss for r in scenario_requests(s, requests)]
        g = lambda name, field: med([r[field] for r in reqs if group_of(ss[0], r) == name and field in r])  # noqa: E731
        oks = [s for s in ss if "error" not in s]
        failed = [s for s in ss if "error" in s]
        warm = [r for r in reqs if group_of(ss[0], r) == "warm"]
        out.append({
            "server": server, "kind": kind, "length": length, "conc": conc,
            "n_cold": sum(group_of(ss[0], r) == "cold" for r in reqs), "n_warm": len(warm), "n_off": sum(group_of(ss[0], r) == "off" for r in reqs),
            "ttft_cold": g("cold", "ttft_ms"), "ttft_warm": g("warm", "ttft_ms"), "ttft_off": g("off", "ttft_ms"),
            "reused_warm": reused_fraction(ss[0], reqs, "warm"),
            "tpot_cold": g("cold", "tpot_ms"), "tpot_warm": g("warm", "tpot_ms"), "tpot_off": g("off", "tpot_ms"),
            "e2el_cold": g("cold", "e2el_ms"), "e2el_warm": g("warm", "e2el_ms"), "e2el_off": g("off", "e2el_ms"),
            "out_tps_cold": med([1000 / r["tpot_ms"] for r in reqs if group_of(ss[0], r) == "cold" and r.get("tpot_ms")]),
            "out_tps_warm": med([1000 / r["tpot_ms"] for r in reqs if group_of(ss[0], r) == "warm" and r.get("tpot_ms")]),
            "prompt_tokens": med([r.get("prompt_tokens") for r in reqs if r.get("prompt_tokens")]),
            "total_out_tps": med([s["out_tokens_per_s_total"] for s in oks if s.get("out_tokens_per_s_total")]),
            "cores": med([s["cores_used"] for s in oks if s.get("cores_used")]),
            "mem_after_load": med([s["memory"]["after_load"] for s in oks if s.get("memory")]),
            "mem_peak": med([peak_of(s) for s in oks if peak_of(s) is not None]),
            "failed": len(failed), "failed_after": med([s.get("n_requests") for s in failed]) if failed else None,
            "starts": len(ss),
        })
    return out


def markdown_tables(scenarios, requests) -> str:
    rows = rows_main(scenarios, requests)
    lines = ["### Time to first token, time per token, end to end (medians over the starts of a cell)", "",
             "| Server | Prompt | Slots | Starts | TTFT cold (s) | TTFT warm (s) | Reused (warm) | TPOT cold (ms) | TPOT warm (ms) | E2E cold (s) | E2E warm (s) | Out tok/s per request (warm) | Total out tok/s | Cores used |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["kind"] != "main":
            continue
        note = "" if not r["failed"] else f" ({r['failed']} of {r['starts']} starts killed for memory)"
        lines.append(f"| {LABELS.get(r['server'], r['server'])} | {fmt(r['prompt_tokens'], 0, unit=' tok')}{note} | {r['conc']} | {r['starts']} | {fmt(r['ttft_cold'], 2, scale=1000)} | {fmt(r['ttft_warm'], 2, scale=1000)} | {fmt(r['reused_warm'], 0, scale=0.01, unit='%') if r['reused_warm'] is not None else '–'} | {fmt(r['tpot_cold'], 0)} | {fmt(r['tpot_warm'], 0)} | {fmt(r['e2el_cold'], 1, scale=1000)} | {fmt(r['e2el_warm'], 1, scale=1000)} | {fmt(r['out_tps_warm'], 1)} | {fmt(r['total_out_tps'], 1)} | {fmt(r['cores'], 2)} |")
    lines += ["", "### Memory and CPU (medians over the starts of a cell; the pod limit is 1,024 MiB)", "",
              "| Server | Prompt | Slots | Memory after load (MiB) | Peak (MiB) | Anon at end (MiB) | Mapped file at end (MiB) | Load (s) |",
              "|---|---|---|---|---|---|---|---|"]
    for (server, kind, length, conc), ss in sorted({(s["server"], s.get("kind"), s.get("length"), s["conc"]): [x for x in scenarios if (x["server"], x.get("kind"), x.get("length"), x["conc"]) == (s["server"], s.get("kind"), s.get("length"), s["conc"])] for s in scenarios if s.get("kind") == "main"}.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][2], kv[0][3])):
        oks = [s for s in ss if "error" not in s]
        ptok = med([r.get("prompt_tokens") for s in ss for r in scenario_requests(s, requests) if r.get("prompt_tokens")])
        lines.append(f"| {LABELS.get(server, server)} | {fmt(ptok, 0, unit=' tok')} | {conc} | {fmt(med([s['memory']['after_load'] for s in oks if s.get('memory')]), 0, 2**20)} | {fmt(med([max(s['memory']['peak_sampled'], s['memory']['peak_cgroup'] or 0) for s in oks if s.get('memory')]), 0, 2**20)} | {fmt(med([s['memory']['anon_end'] for s in oks if s.get('memory')]), 0, 2**20)} | {fmt(med([s['memory']['file_end'] for s in oks if s.get('memory')]), 0, 2**20)} | {fmt(med([s['load_s'] for s in oks if s.get('load_s')]), 1)} |")
    controls = [r for r in rows if r["kind"] == "control"]
    if controls:
        lines += ["", "### Control: caching off against a cold request with caching on (1,024-token prompt, 1 slot)", "",
                  "| Server | TTFT caching off (s) | TTFT cold, caching on (s) | TPOT off (ms) | TPOT cold on (ms) |", "|---|---|---|---|---|"]
        cold = {(r["server"], r["length"], r["conc"]): r for r in rows if r["kind"] == "main"}
        for r in controls:
            c = cold.get((r["server"], r["length"], r["conc"]))
            lines.append(f"| {LABELS.get(r['server'], r['server'])} | {fmt(r['ttft_off'], 2, scale=1000)} | {fmt(c['ttft_cold'] if c else None, 2, scale=1000)} | {fmt(r['tpot_off'], 0)} | {fmt(c['tpot_cold'] if c else None, 0)} |")
    caps = [(s, scenario_requests(s, requests)) for s in scenarios if s.get("kind") == "capacity" and "error" not in s]
    if caps:
        lines += ["", "### Cache capacity: K distinct 1,024-token prompts asked twice, 1 slot (second pass)", "",
                  "| Server | K | Prompts | Reused (pass 1) | Reused (pass 2) | TTFT pass 2 (s) |", "|---|---|---|---|---|---|"]
        for s, reqs in sorted(caps, key=lambda x: (ORDER.index(x[0]["server"]), x[0]["k"])):
            ptok = med([r.get("prompt_tokens") for r in reqs if r.get("prompt_tokens")])
            lines.append(f"| {LABELS.get(s['server'], s['server'])} | {s['k']} | {fmt(ptok, 0, unit=' tok')} | {fmt(reused_fraction(s, reqs, 'pass1'), 0, scale=0.01, unit='%')} | {fmt(reused_fraction(s, reqs, 'pass2'), 0, scale=0.01, unit='%')} | {fmt(med([r['ttft_ms'] for r in reqs if group_of(s, r) == 'pass2']), 2, scale=1000)} |")
    kvs = [s for s in scenarios if s.get("kind") == "kv" and "error" not in s]
    if kvs:
        lines += ["", "### Key/value cache type (2,048-token prompt, 1 slot; the same prompts go to every type, answers are greedy)", "",
                  "| Server | KV type | Peak (MiB) | TPOT warm (ms) | Reused (warm) | Same answer as f16 |", "|---|---|---|---|---|---|"]
        for server in sorted({s["server"] for s in kvs}, key=ORDER.index):
            mine = {s["kv"]: s for s in kvs if s["server"] == server}
            base = {r["tag"]: (r.get("generated"), r.get("reasoning")) for r in scenario_requests(mine["f16"], requests) if "tag" in r}
            for kv, s in sorted(mine.items()):
                reqs = scenario_requests(s, requests)
                tpot = med([r["tpot_ms"] for r in reqs if group_of(s, r) == "warm" and "tpot_ms" in r])
                peak = peak_of(s)
                same = sum(1 for r in reqs if r.get("tag") in base and (r.get("generated"), r.get("reasoning")) == base[r["tag"]])
                lines.append(f"| {LABELS.get(server, server)} | {kv} | {fmt(peak, 0, 2**20)} | {fmt(tpot, 0)} | {fmt(reused_fraction(s, reqs, 'warm'), 0, scale=0.01, unit='%')} | {same} of {len(base)} |")
    ubs = [s for s in scenarios if s.get("kind") == "ubatch" and "error" not in s]
    if ubs:
        lines += ["", "### Reuse granularity: llama.cpp's ubatch (1,024-token prompt, 1 slot)", "",
                  "| Server | ubatch | Re-read on a warm request (tokens) | TTFT cold (s) | TTFT warm (s) | Prompt read cold (tok/s) |", "|---|---|---|---|---|---|"]
        for s in sorted(ubs, key=lambda s: (ORDER.index(s["server"]), int(s["flags"][s["flags"].index("-ub") + 1]))):
            ub = int(s["flags"][s["flags"].index("-ub") + 1])
            reqs = scenario_requests(s, requests)
            warm = [r for r in reqs if group_of(s, r) == "warm" and r.get("prompt_evaluated") is not None]
            cold = [r for r in reqs if group_of(s, r) == "cold"]
            reread = med([r["prompt_evaluated"] for r in warm])
            ptok = med([r["prompt_tokens"] for r in reqs if r.get("prompt_tokens")])
            cold_ttft = med([r["ttft_ms"] for r in cold])
            rate = med([r["prompt_tokens"] / (r["ttft_ms"] / 1000) for r in cold]) if cold else None
            lines.append(f"| {LABELS.get(s['server'], s['server'])} | {ub} | {fmt(reread, 0)} of {fmt(ptok, 0)} | {fmt(cold_ttft, 2, scale=1000)} | {fmt(med([r['ttft_ms'] for r in warm]), 2, scale=1000)} | {fmt(rate, 0)} |")
    return "\n".join(lines) + "\n"


def plot_cells(scenarios, requests, run_dir: Path, field: str, ylabel: str, scale: float, name: str, title: str):
    """A row per server and a column per slot count; dots are requests, hollow cold and filled warm."""
    servers = [s for s in ORDER if any(x["server"] == s and x.get("kind") == "main" for x in scenarios)]
    fig, axes = plt.subplots(len(servers), 3, figsize=(13, 3.2 * len(servers)), squeeze=False, sharey="row")
    for i, server in enumerate(servers):
        for j, conc in enumerate((1, 2, 4)):
            ax = axes[i][j]
            for s in scenarios:
                if s["server"] != server or s.get("kind") != "main" or s["conc"] != conc:
                    continue
                for r in scenario_requests(s, requests):
                    if field not in r:
                        continue
                    warm = group_of(s, r) == "warm"
                    ax.plot(r["prompt_tokens"], r[field] / scale, "o", ms=4.5, mfc=COLORS[server] if warm else "none", mec=COLORS[server], alpha=0.85)
            ax.set_title(f"{LABELS[server].split(' · ')[0]} · {conc} slot{'s' if conc > 1 else ''}", fontsize=10)
            ax.set_xscale("log")
            ax.set_xticks([288, 1056, 2080])
            ax.set_xticklabels(["256", "1024", "2048"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.grid(alpha=0.3)
            if i == len(servers) - 1:
                ax.set_xlabel("prompt tokens")
            if j == 0:
                ax.set_ylabel(ylabel)
    fig.suptitle(f"{title}  (hollow: cold, first request on a fresh server · filled: warm, prefix reusable)", fontsize=11)
    fig.tight_layout()
    out = run_dir / "graphs" / name
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_memory(scenarios, run_dir: Path):
    servers = [s for s in ORDER if any(x["server"] == s and x.get("kind") == "main" for x in scenarios)]
    fig, axes = plt.subplots(1, len(servers), figsize=(4.2 * len(servers), 3.6), squeeze=False)
    marks = {256: "o", 1024: "s", 2048: "^"}
    for i, server in enumerate(servers):
        ax = axes[0][i]
        for s in scenarios:
            if s["server"] != server or s.get("kind") != "main" or peak_of(s) is None:
                continue
            m = s["memory"]
            peak = peak_of(s) / 2**20
            ax.plot(s["conc"], peak, marks[s["length"]], color=COLORS[server], ms=7, label=f"{s['length']}-token prompt" if s["conc"] == 1 else None)
            ax.plot(s["conc"], m["after_load"] / 2**20, marks[s["length"]], color=COLORS[server], mfc="white", ms=5)
        ax.axhline(1024, color="k", ls="--", lw=0.8)
        ax.text(0.55, 1044, "pod limit 1 GiB", fontsize=8)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 4])
        ax.set_xticklabels(["1", "2", "4"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("slots (concurrent requests)")
        if i == 0:
            ax.set_ylabel("cgroup memory (MiB)")
        ax.set_title(LABELS[server], fontsize=9)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
    fig.suptitle("Memory per server start: filled = peak over the scenario, hollow = right after the model loaded", fontsize=11)
    fig.tight_layout()
    (run_dir / "graphs").mkdir(exist_ok=True)
    fig.savefig(run_dir / "graphs" / "memory.png", dpi=130)
    plt.close(fig)


def bench_serve_shape(s: dict, reqs: list[dict], group: str) -> dict:
    """The fields of vLLM's benchmark_serving result for one request group of one scenario."""
    rs = [r for r in reqs if group_of(s, r) == group and "ttft_ms" in r]
    if not rs:
        return {"completed": 0}
    def q(values, p):
        return float(np.percentile(values, p)) if values else None
    ttft = [r["ttft_ms"] for r in rs]
    tpot = [r["tpot_ms"] for r in rs]
    itl = [x for r in rs for x in r["itl_ms"]]
    e2el = [r["e2el_ms"] for r in rs]
    out = sum(r["output_tokens"] for r in rs)
    return {
        "completed": len(rs),
        "total_input_tokens": sum(r.get("prompt_tokens") or 0 for r in rs),
        "total_output_tokens": out,
        "output_throughput": out / (sum(e2el) / 1000) if sum(e2el) else None,
        "mean_ttft_ms": float(np.mean(ttft)), "median_ttft_ms": q(ttft, 50), "std_ttft_ms": float(np.std(ttft)), "p90_ttft_ms": q(ttft, 90), "p99_ttft_ms": q(ttft, 99),
        "mean_tpot_ms": float(np.mean(tpot)), "median_tpot_ms": q(tpot, 50), "p90_tpot_ms": q(tpot, 90), "p99_tpot_ms": q(tpot, 99),
        "mean_itl_ms": float(np.mean(itl)), "median_itl_ms": q(itl, 50), "p90_itl_ms": q(itl, 90), "p99_itl_ms": q(itl, 99),
        "mean_e2el_ms": float(np.mean(e2el)), "median_e2el_ms": q(e2el, 50), "p90_e2el_ms": q(e2el, 90), "p99_e2el_ms": q(e2el, 99),
    }


def bench_serve_files(scenarios, requests, run_dir: Path):
    out = run_dir / "bench_serve"
    out.mkdir(exist_ok=True)
    for s in scenarios:
        reqs = scenario_requests(s, requests)
        groups = sorted({group_of(s, r) for r in reqs} - {"error"})
        shape = {
            "date": s["t_start"], "backend": s["framework"], "model_id": s["model"], "num_prompts": len(reqs),
            "max_concurrency": s.get("conc"), "duration": s.get("wall_seconds"), "completed": sum("ttft_ms" in r for r in reqs),
            "total_input_tokens": s.get("prompt_tokens_total"), "total_output_tokens": s.get("output_tokens_total"),
            "request_throughput": sum("ttft_ms" in r for r in reqs) / s["wall_seconds"] if s.get("wall_seconds") else None,
            "output_throughput": s.get("out_tokens_per_s_total"),
            "scenario": s["id"], "flags": s.get("flags"), "limits": s.get("limits"), "memory_limit": s.get("memory_limit"),
            "memory": s.get("memory"), "cpu_seconds": s.get("cpu_seconds"), "cores_used": s.get("cores_used"), "load_s": s.get("load_s"),
            "error": s.get("error"),
            "by_group": {g: bench_serve_shape(s, reqs, g) for g in groups},
        }
        (out / f"{s['id']}.json").write_text(json.dumps(shape, indent=1) + "\n")


def write_summary(run_dir: Path) -> Path:
    scenarios, requests = load(run_dir)
    graphs = run_dir / "graphs"
    plot_cells(scenarios, requests, run_dir, "ttft_ms", "TTFT (s)", 1000, "ttft.png", "Time to first token")
    plot_cells(scenarios, requests, run_dir, "tpot_ms", "TPOT (ms)", 1, "tpot.png", "Time per output token")
    plot_cells(scenarios, requests, run_dir, "e2el_ms", "E2E latency (s)", 1000, "e2el.png", "End-to-end latency")
    plot_memory(scenarios, run_dir)
    bench_serve_files(scenarios, requests, run_dir)
    rows = rows_main(scenarios, requests)
    with (run_dir / "summary.csv").open("w") as f:
        keys = ["server", "kind", "length", "conc", "starts", "n_cold", "n_warm", "n_off", "prompt_tokens", "ttft_cold", "ttft_warm", "ttft_off", "reused_warm", "tpot_cold", "tpot_warm", "tpot_off", "e2el_cold", "e2el_warm", "e2el_off", "out_tps_cold", "out_tps_warm", "total_out_tps", "cores", "mem_after_load", "mem_peak", "failed", "failed_after"]
        w = __import__("csv").DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    text = markdown_tables(scenarios, requests)
    text += "\n### Graphs\n\n"
    for g in ("ttft.png", "tpot.png", "e2el.png", "memory.png"):
        text += f"- `graphs/{g}`\n"
    (run_dir / "summary.md").write_text(text)
    return run_dir / "summary.md"
