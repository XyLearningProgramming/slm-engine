"""Plots: every server in one graph, the dots of one condition side by side and joined.

One figure per metric. The x axis is the condition (prompt length, or slot count for memory); the servers sit
dodged beside each other at each position, so dots that share a condition are comparable at a glance. Each dot
is one request (hollow: cold, the first wave on a fresh server; filled: warm, a later wave), the large dot is the
cell's median, and the line joins one server's medians across conditions. Several results directories can be
plotted together (another machine, a later run); a server seen on two machines is drawn with the line style of
the machine.

Adding a server needs no change here: unknown keys get a color and their key as label. `LABELS` and `COLORS`
only name the servers measured so far.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {
    "llamacpp-qwen35": "llama.cpp · Qwen3.5-0.8B · 1 GiB",
    "llamacpp-qwen35-free": "llama.cpp · Qwen3.5-0.8B · 3 GiB",
    "llamacpp-qwen06": "llama.cpp · Qwen3-0.6B · 1 GiB",
    "llamacpp-qwen06-free": "llama.cpp · Qwen3-0.6B · 3 GiB",
    "vllm-qwen06": "vLLM CPU · Qwen3-0.6B · 6 GiB",
    "slm-qwen35-x86": "slm-engine amd64 · Qwen3.5-0.8B · F16 KV",
    "slm-qwen35-x86-q4": "slm-engine amd64 · Qwen3.5-0.8B · Q4 KV",
    "slm-qwen35-scalar": "slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB",
    "slm-qwen35": "slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB",  # the key before the kernel tag existed
}
COLORS = {
    "llamacpp-qwen35": "#1f77b4",
    "llamacpp-qwen35-free": "#5fa8e0",
    "llamacpp-qwen06": "#d62728",
    "llamacpp-qwen06-free": "#f08a7a",
    "vllm-qwen06": "#2ca02c",
    "slm-qwen35-scalar": "#9467bd",
    "slm-qwen35": "#9467bd",
}
ORDER = [key for key in LABELS if not key.startswith("slm-")] + [key for key in LABELS if key.startswith("slm-")]
PALETTE = ["#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
LENGTHS = (256, 1024, 2048)
SLOTS = (1, 2, 4)
DODGE = 0.22


def load(runs: list[Path]) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Scenarios and requests of every results directory, and each server's label (with the machine when several)."""
    scenarios, requests, machines = [], [], {}
    for run in runs:
        meta = json.loads((run / "meta.json").read_text())
        site = {"arm64": "arm64", "x86_64": "x86-64"}.get(meta.get("host", {}).get("machine", ""), meta.get("host", {}).get("machine", ""))
        scenarios += [json.loads(line) for line in (run / "scenarios.jsonl").open()]
        requests += [json.loads(line) for line in (run / "requests.jsonl").open()]
        for s in scenarios:
            if "error" not in s:
                machines.setdefault(s["server"], set()).add(site)
    labels = {key: LABELS.get(key, key) + (f" · {'/'.join(sorted(m))}" if len(m) > 1 else "") for key, m in machines.items()}
    return scenarios, requests, labels


def site_of(scenario: dict) -> str:
    return scenario.get("site", "")


def series_of(s: dict) -> str:
    return s["server"]


def color_for(key: str, assigned: dict) -> str:
    if key not in assigned:
        assigned[key] = COLORS.get(key, PALETTE[len(assigned) % len(PALETTE)])
    return assigned[key]


def group_of(s: dict, r: dict) -> str:
    if s["kind"] == "capacity":
        return f"pass{r['wave']}"
    if not s["cache"]:
        return "off"
    return "cold" if r["wave"] == 1 else "warm"


def cells(scenarios, requests, kind: str = "main"):
    """(server, length, slots, group) → the requests of that cell over every start, and the starts themselves."""
    out: dict[tuple, list] = {}
    for s in scenarios:
        if s.get("kind") != kind:
            continue
        for r in requests:
            if r["scenario"] == s["id"] and "error" not in r:
                out.setdefault((s["server"], s["length"], s["conc"], group_of(s, r)), []).append((r, s))
    return out


def killed(scenarios) -> set[tuple]:
    return {(s["server"], s["length"], s["conc"]) for s in scenarios if s.get("kind") == "main" and "error" in s}


def metric_figure(scenarios, requests, field: str, scale: float, ylabel: str, title: str, out: Path, log: bool = True):
    data = cells(scenarios, requests)
    dead = killed(scenarios)
    servers = sorted({k[0] for k in data}, key=lambda k: ORDER.index(k) if k in ORDER else 99)
    colors = {s: color_for(s, {}) for s in servers}
    rows = ("cold", "warm")
    fig, axes = plt.subplots(len(rows), len(SLOTS), figsize=(4.6 * len(SLOTS), 4.0 * len(rows)), squeeze=False, sharey=True)
    for i, group in enumerate(rows):
        for j, slots in enumerate(SLOTS):
            ax = axes[i][j]
            for n, server in enumerate(servers):
                offset = (n - (len(servers) - 1) / 2) * DODGE
                xs, ys = [], []
                for x, length in enumerate(LENGTHS):
                    rs = [r for r, _ in data.get((server, length, slots, group), []) if field in r]
                    if rs:
                        jitter = np.random.default_rng(len(rs)).uniform(-0.045, 0.045, len(rs))
                        ax.scatter(np.full(len(rs), x + offset) + jitter, [r[field] / scale for r in rs], s=9, color=colors[server], alpha=0.35, linewidths=0, zorder=2)
                        y = float(np.median([r[field] for r in rs])) / scale
                        ax.plot(x + offset, y, "o", ms=8, color=colors[server], mfc=colors[server] if group == "warm" else "white", mec=colors[server], mew=1.6, zorder=4)
                        xs.append(x + offset)
                        ys.append(y)
                    if group == "cold" and (server, length, slots) in dead:
                        ax.plot(x + offset, 0.965, "x", color=colors[server], transform=ax.get_xaxis_transform(), ms=8, mew=1.8, clip_on=False, zorder=5)
                if xs:
                    ax.plot(xs, ys, "-", color=colors[server], lw=1.2, alpha=0.8, zorder=3)
            ax.set_xticks(range(len(LENGTHS)))
            ax.set_xticklabels([f"{L}" for L in LENGTHS])
            ax.set_xlim(-0.6, len(LENGTHS) - 0.4)
            if log:
                ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{slots} slot{'s' if slots > 1 else ''}" + (" · cold (first request on a fresh server)" if group == "cold" else " · warm (prefix reusable)"), fontsize=10)
            if i == len(rows) - 1:
                ax.set_xlabel("prompt tokens")
            if j == 0:
                ax.set_ylabel(ylabel)
    handles = [plt.Line2D([], [], color=colors[s], marker="o", ms=7, label=LABELS.get(s, s)) for s in servers]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(servers), 5), fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{title}  ·  small dots: one request; large: median of the cell; line: one server across prompt lengths; ×: the server was killed for memory", fontsize=10, y=0.955)
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def memory_figure(scenarios, requests, out: Path):
    servers = sorted({s["server"] for s in scenarios if s.get("kind") == "main"}, key=lambda k: ORDER.index(k) if k in ORDER else 99)
    colors = {s: color_for(s, {}) for s in servers}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, what in zip(axes, ("peak", "after_load")):
        for n, server in enumerate(servers):
            xs, ys = [], []
            for x, slots in enumerate(SLOTS):
                values = [peak_of(s, what) / 2**20 for s in scenarios if s.get("kind") == "main" and s["server"] == server and s["conc"] == slots and peak_of(s, what)]
                if values:
                    ax.plot(x + (n - (len(servers) - 1) / 2) * DODGE, float(np.median(values)), "o", ms=9, color=colors[server], mfc=colors[server] if what == "peak" else "white", mec=colors[server], mew=1.6)
                    xs.append(x + (n - (len(servers) - 1) / 2) * DODGE)
                    ys.append(float(np.median(values)))
            if xs:
                ax.plot(xs, ys, "-", color=colors[server], lw=1.2, alpha=0.8)
        ax.axhline(1024, color="k", ls="--", lw=0.8)
        ax.text(2.35, 1024 * 1.05, "pod limit 1 GiB", fontsize=8, ha="right")
        ax.set_yscale("log")
        ax.set_xticks(range(len(SLOTS)))
        ax.set_xticklabels([str(s) for s in SLOTS])
        ax.set_xlabel("slots (concurrent requests)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("peak over the scenario" if what == "peak" else "right after the model loaded", fontsize=10)
    axes[0].set_ylabel("cgroup memory (MiB)")
    handles = [plt.Line2D([], [], color=colors[s], marker="o", ms=7, label=LABELS.get(s, s)) for s in servers]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(servers), 5), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Memory per server start (median over the starts of a cell; the model file's pages count)", fontsize=10, y=0.93)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def reuse_figure(scenarios, requests, out: Path):
    """Tokens not read again on a warm request, over its prompt tokens, per server and prompt length."""
    data = cells(scenarios, requests)
    servers = sorted({k[0] for k in data}, key=lambda k: ORDER.index(k) if k in ORDER else 99)
    colors = {s: color_for(s, {}) for s in servers}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for n, server in enumerate(servers):
        xs, ys = [], []
        for x, length in enumerate(LENGTHS):
            values = reuse_values(server, length, data)
            if values:
                offset = (n - (len(servers) - 1) / 2) * DODGE
                ax.plot(np.full(len(values), x + offset), values, "o", ms=4, color=colors[server], alpha=0.6, mfc=colors[server], mec="none")
                xs.append(x + offset)
                ys.append(float(np.median(values)))
        if xs:
            ax.plot(xs, ys, "-", color=colors[server], lw=1.2)
    ax.set_xticks(range(len(LENGTHS)))
    ax.set_xticklabels([str(L) for L in LENGTHS])
    ax.set_xlim(-0.6, len(LENGTHS) - 0.4)
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("prompt tokens")
    ax.set_ylabel("tokens reused (warm)")
    ax.grid(axis="y", alpha=0.3)
    handles = [plt.Line2D([], [], color=colors[s], marker="o", ms=7, label=LABELS.get(s, s)) for s in servers]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="lower right")
    ax.set_title("Prefix reuse on a warm request (one dot per request, 1 to 4 slots pooled)", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def reuse_values(server: str, length: int, data: dict) -> list[float]:
    out = []
    for (srv, ln, _, group), items in data.items():
        if srv != server or ln != length or group != "warm":
            continue
        for r, s in items:
            if r.get("prompt_cached") is not None and r.get("prompt_tokens"):
                out.append(r["prompt_cached"] / r["prompt_tokens"])
    waves = {}
    for (srv, ln, _, group), items in data.items():
        if srv != server or ln != length or group != "warm":
            continue
        for r, s in items:
            wave = next((w for w in s.get("waves", []) if w["wave"] == r["wave"]), None)
            if wave and wave.get("queries"):
                out.append(wave.get("hits", 0) / wave["queries"])
    return out


def peak_of(s: dict, what: str) -> float | None:
    m = s.get("memory") or {}
    if what == "after_load":
        return m.get("after_load")
    values = [v for v in (m.get("peak_sampled"), m.get("peak_cgroup")) if isinstance(v, (int, float))]
    return max(values) if values else None


def plot(runs: list[Path], out: Path) -> list[Path]:
    scenarios, requests, _ = load(runs)
    metric_figure(scenarios, requests, "ttft_ms", 1000, "TTFT (s)", "Time to first token", out / "ttft.png")
    metric_figure(scenarios, requests, "tpot_ms", 1, "TPOT (ms)", "Time per output token", out / "tpot.png")
    metric_figure(scenarios, requests, "e2el_ms", 1000, "E2E latency (s)", "End-to-end latency", out / "e2el.png")
    memory_figure(scenarios, requests, out / "memory.png")
    reuse_figure(scenarios, requests, out / "reuse.png")
    return [out / name for name in ("ttft.png", "tpot.png", "e2el.png", "memory.png", "reuse.png")]
