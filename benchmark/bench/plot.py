"""The native AVX2 run shows a CPU comparison and a memory breakdown. Other matrices use the original detail plots.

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
import numpy as np  # noqa: E402

from .report import complete

LABELS = {
    "llamacpp-qwen35": "llama.cpp · Qwen3.5-0.8B · 1 GiB",
    "llamacpp-qwen35-free": "llama.cpp · Qwen3.5-0.8B · 3 GiB",
    "llamacpp-qwen06": "llama.cpp · Qwen3-0.6B · 1 GiB",
    "llamacpp-qwen06-free": "llama.cpp · Qwen3-0.6B · 3 GiB",
    "vllm-qwen06": "vLLM CPU · Qwen3-0.6B · 6 GiB",
    "llamacpp-qwen35-x86": "llama.cpp · Qwen3.5-0.8B · Q8_0 KV",
    "slm-qwen35-x86": "slm-engine · Qwen3.5-0.8B · F16 KV",
    "slm-qwen35-x86-q4": "slm-engine · Qwen3.5-0.8B · Q4 KV",
    "slm-qwen35-scalar": "slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB",
    "slm-qwen35": "slm-engine · scalar kernels · Qwen3.5-0.8B · 1 GiB",  # the key before the kernel tag existed
}
COLORS = {
    "llamacpp-qwen35": "#1f77b4",
    "llamacpp-qwen35-free": "#5fa8e0",
    "llamacpp-qwen06": "#d62728",
    "llamacpp-qwen06-free": "#f08a7a",
    "vllm-qwen06": "#2ca02c",
    "llamacpp-qwen35-x86": "#C25C28",
    "slm-qwen35-x86": "#5968AC",
    "slm-qwen35-x86-q4": "#007B78",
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


def server_colors(servers):
    return {s: COLORS.get(s, PALETTE[i % len(PALETTE)]) for i, s in enumerate(servers)}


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
        if s.get("kind") != kind or not complete(s):
            continue
        for r in requests:
            if r["scenario"] == s["id"] and "error" not in r:
                out.setdefault((s["server"], s["length"], s["conc"], group_of(s, r)), []).append((r, s))
    return out


def killed(scenarios) -> set[tuple]:
    return {(s["server"], s["length"], s["conc"]) for s in scenarios if s.get("kind") == "main" and s.get("oom_killed")}


def metric_figure(scenarios, requests, field: str, scale: float, ylabel: str, title: str, out: Path, log: bool = True):
    data = cells(scenarios, requests)
    dead = killed(scenarios)
    servers = sorted({k[0] for k in data}, key=lambda k: ORDER.index(k) if k in ORDER else 99)
    colors = server_colors(servers)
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
            ax.set_xticklabels([f"{L:,}" for L in LENGTHS])
            ax.set_xlim(-0.6, len(LENGTHS) - 0.4)
            if log:
                ax.set_yscale("log")
            ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{slots} slot{'s' if slots > 1 else ''}" + (" · cold (first request on a fresh server)" if group == "cold" else " · warm (prefix reusable)"), fontsize=10)
            if i == len(rows) - 1:
                ax.set_xlabel("shared prefix (tokens)")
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
    colors = server_colors(servers)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, what in zip(axes, ("peak", "after_load")):
        for n, server in enumerate(servers):
            xs, ys = [], []
            for x, slots in enumerate(SLOTS):
                values = [peak_of(s, what) / 2**20 for s in scenarios if s.get("kind") == "main" and complete(s) and s["server"] == server and s["conc"] == slots and peak_of(s, what)]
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
    colors = server_colors(servers)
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
    ax.set_xlabel("shared prefix (tokens)")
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
                continue
            wave = next((w for w in s.get("waves", []) if w["wave"] == r["wave"]), None)
            if wave and wave.get("queries") and "hits" in wave:
                out.append(wave["hits"] / wave["queries"])
    return out


def peak_of(s: dict, what: str) -> float | None:
    m = s.get("memory") or {}
    if what == "after_load":
        return m.get("after_load")
    values = [v for v in (m.get("peak_sampled"), m.get("peak_cgroup")) if isinstance(v, (int, float))]
    return max(values) if values else None


# The old vLLM measurement used different hardware, weights and chat framing.
# Keep it out of the current run's request set, medians and throughput tables.
VLLM_RUN = Path(__file__).resolve().parent.parent / "results" / "20261231T120228"
COMPARISON = {
    "slm-qwen35-x86-q4": ("slm-engine · Q4 KV", "#007B78", "o", "-"),
    "llamacpp-qwen35-x86": ("llama.cpp · Q8_0 KV", "#C25C28", "s", "-"),
    "vllm-qwen06": ("vLLM CPU · archived", "#675B97", "D", "--"),
}


def comparison_values(scenarios, requests, server):
    """Median first and third wave waits and per-request decode speed by stream count and length."""
    from .report import rows_main

    starts = [s for s in scenarios if s["server"] == server and s["kind"] == "main" and s["cache"]]
    points = {}
    for row in rows_main(starts, requests):
        key = row["conc"], row["length"]
        if row["oom"] == row["starts"]:
            points[key] = None
            continue
        waves = row["prompt_waves"]
        count = (row["starts"] - row["failed"]) * row["conc"]
        if ([w["wave"] for w in waves] != [1, 2, 3] or any(w["requests"] != count for w in waves)
                or row["decode_tps"] is None):
            raise ValueError(f"Incomplete measurements for {server} at {key}")
        points[key] = (waves[0]["ttft_ms"] / 1000, waves[2]["ttft_ms"] / 1000, row["decode_tps"])
    return points


def comparison_figure(scenarios, requests, cpu: str, out: Path):
    """Use a shared scale per row to make the cost of concurrency visible."""
    from .report import load as load_run

    data = {}
    for server in COMPARISON:
        source = load_run(VLLM_RUN) if server == "vllm-qwen06" else (scenarios, requests)
        data[server] = comparison_values(*source, server)
    cpu = cpu.split(" @ ")[0].replace("(R)", "").replace("(TM)", "")
    ink, muted = "#142D40", "#476175"
    fig, axes = plt.subplots(3, len(SLOTS), figsize=(12.5, 9.2), sharey="row", sharex=True)
    fig.subplots_adjust(left=0.151, bottom=0.15, top=0.735, right=0.982, wspace=0.21, hspace=0.28)
    fig.text(0.043, 0.931, "CPU inference by concurrency", weight="bold", color=ink, fontsize=20)
    fig.text(0.965, 0.933, "2 CPUs   /   3 waves   /   64 output tokens per request",
             ha="right", color=muted, fontsize=11)
    for x, (label, color, marker, style) in zip((0.044, 0.305, 0.655), COMPARISON.values()):
        fig.add_artist(plt.Line2D([x, x + 0.043], [0.873] * 2, transform=fig.transFigure,
                                 color=color, linestyle=style, lw=2.2))
        fig.add_artist(plt.Line2D([x + 0.0215], [0.873], transform=fig.transFigure, marker=marker,
                                 mfc="white" if style == "--" else color, mec=color, mew=1.8, ms=7))
        fig.text(x + 0.055, 0.866, label, weight="bold", color=ink, fontsize=11)
    fig.text(0.043, 0.82, f"Qwen3.5-0.8B Q4_K_M   /   {cpu}   /   AVX2   /   1 GiB", color=muted, fontsize=10)
    fig.text(0.655, 0.82, "Qwen3-0.6B FP16   /   Apple M4   /   6 GiB", color=muted, fontsize=10)
    titles = [("First wave", "First token (s)"), ("Third wave", "First token (s)"), ("Decode", "Tokens/s\nper stream")]
    for row, (title, unit) in enumerate(titles):
        center = (axes[row, 0].get_position().y0 + axes[row, 0].get_position().y1) / 2
        fig.text(0.022, center + 0.015, title, fontsize=12, weight="bold", color=ink)
        fig.text(0.022, center - 0.014, unit, fontsize=10, color=muted, va="top", linespacing=1.35)
        top = max(point[row] for values in data.values() for point in values.values() if point) * 1.12
        for col, slots in enumerate(SLOTS):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(f"{slots} stream" + ("s" if slots != 1 else ""), pad=13,
                             fontsize=13, weight="bold", color=ink)
            labels = []
            for i, (server, (_, color, marker, style)) in enumerate(COMPARISON.items()):
                points = [data[server][slots, length] for length in LENGTHS]
                y = [point[row] if point else np.nan for point in points]
                x = np.arange(len(LENGTHS)) + (i - 1) * 0.045
                ax.plot(x, y, color=color, marker=marker, ls=style, lw=2.1, ms=6.5,
                        mfc="white" if style == "--" else color, mew=1.6)
                if points[-1]:
                    labels.append((y[-1], color))
                if row == 2:
                    for j, point in enumerate(points):
                        if point is None:
                            ax.text(j, -0.35, "× OOM", color=color, fontsize=9, weight="bold",
                                    ha="center", transform=ax.get_xaxis_transform())
            # Offset endpoint labels for servers with nearly identical results.
            floor = 0.06 * top
            for value, color in sorted(labels):
                position = max(value, floor)
                ax.text(2.14, position, format(value, ".2f" if row < 2 else ".1f"),
                        va="center", color=color, fontsize=9.5, weight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
                floor = position + 0.145 * top
            ax.set_xlim(-0.14, 2.62)
            ax.set_ylim(0, top)
            ax.set_xticks(range(len(LENGTHS)), [f"{length:,}" for length in LENGTHS])
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
            ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors=muted, labelleft=True)
            ax.grid(axis="y", color="#DEE6EB", lw=0.9)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
    fig.text(0.535, 0.077, "Shared prefix length in tokens", ha="center", color=ink, fontsize=11, weight="bold")
    fig.text(0.5, 0.025, "One stream on AVX2 uses three starts. All other points use one start. OOM marks runs that exceeded the memory limit.",
             ha="center", color=muted, fontsize=9.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=145)
    plt.close(fig)


def memory_breakdown(report, out: Path):
    """RSS measures pages. The adjacent panel sizes the buffers from model dimensions."""
    ink, muted = "#142D40", "#476175"
    mib = 2**20
    samples = report["snapshots"]
    fig, (rss, step) = plt.subplots(1, 2, figsize=(12, 5.45))
    fig.subplots_adjust(left=0.077, bottom=0.19, top=0.68, right=0.97, wspace=0.47)
    fig.text(0.043, 0.893, "Where slm-engine uses memory", weight="bold", color=ink, fontsize=20)
    fig.text(0.043, 0.823, "Qwen3.5-0.8B   /   Q4 KV   /   1 GiB limit   /   One stream   /   1,024 shared tokens", color=muted, fontsize=11)
    rss.set_title("Resident memory · MiB", loc="left", color=ink, weight="bold", fontsize=13, pad=14)
    x = np.arange(len(samples))
    bottom = np.zeros(len(samples))
    for key, label, color in (("gguf", "GGUF file", "#254866"), ("pool", "Cache pool", "#007B78"),
                              ("rest", "Other process memory", "#C6D4E1")):
        sizes = np.array([s[key] if key != "rest" else s["heap"] + s["other"] for s in samples]) / mib
        rss.bar(x, sizes, 0.66, bottom=bottom, label=label, color=color)
        for i, size in enumerate(sizes):
            if size > 45:
                rss.text(i, bottom[i] + size / 2, f"{size:.0f}", ha="center", va="center",
                         fontsize=9, color=ink if key == "rest" else "white")
        bottom += sizes
    for i, total in enumerate(bottom):
        rss.text(i, total + 20, f"{total:.0f}", ha="center", weight="bold", fontsize=11, color=ink)
    rss.set_xticks(x, [s["stage"] for s in samples])
    rss.set_ylim(0, 1100)
    rss.set_yticks([0, 256, 512, 768, 1024])
    rss.grid(axis="y", color="#DEE6EB")
    rss.set_axisbelow(True)
    rss.legend(loc="upper center", bbox_to_anchor=(0.47, -0.15), frameon=False, ncol=3,
               handlelength=1, columnspacing=1.45, fontsize=9, labelcolor=ink)
    buffers = report["step_buffers"]
    step.set_title(f"Step budget · {sum(buffers.values()) / mib:.2f} MiB", loc="left",
                   color=ink, weight="bold", fontsize=13, pad=14)
    bars = step.barh(list(buffers), np.array(list(buffers.values())) / mib, color="#4777A0", height=0.55)
    step.bar_label(bars, padding=6, fmt="%.2f", color=ink, weight="bold", fontsize=10)
    step.set_xlim(0, max(buffers.values()) / mib * 1.22)
    step.invert_yaxis()
    step.set_xticks([])
    step.text(0, -0.23, f"Capacity for {report['step_tokens']} tokens and one logits row.\nThese buffers contribute to other process memory.",
              transform=step.transAxes, color=muted, fontsize=9.5, linespacing=1.5)
    for ax in (rss, step):
        ax.tick_params(axis="both", length=0, pad=7, colors=muted, labelsize=10)
        ax.spines[:].set_visible(False)
    fig.savefig(out, dpi=145)
    plt.close(fig)


def plot(runs: list[Path], out: Path) -> list[Path]:
    scenarios, requests, _ = load(runs)
    meta = json.loads((runs[0] / "meta.json").read_text()) if len(runs) == 1 else {}
    if meta.get("isa") == "AVX2":
        comparison_figure(scenarios, requests, meta["host"]["cpu"], out / "comparison.png")
        paths = [out / "comparison.png"]
        memory = runs[0] / "memory.json"
        if memory.is_file():
            memory_breakdown(json.loads(memory.read_text()), out / "memory.png")
            paths.append(out / "memory.png")
        return paths
    metric_figure(scenarios, requests, "ttft_ms", 1000, "TTFT (s)", "Time to first token", out / "ttft.png")
    metric_figure(scenarios, requests, "tpot_ms", 1, "TPOT (ms)", "Time per output token", out / "tpot.png")
    metric_figure(scenarios, requests, "e2el_ms", 1000, "E2E latency (s)", "End-to-end latency", out / "e2el.png")
    memory_figure(scenarios, requests, out / "memory.png")
    reuse_figure(scenarios, requests, out / "reuse.png")
    return [out / name for name in ("ttft.png", "tpot.png", "e2el.png", "memory.png", "reuse.png")]
