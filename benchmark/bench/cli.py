"""Command line: prepare the models and corpus, cut the prompts, probe the plumbing, then run the matrix."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import prompts
from .runner import DockerRunner, copy_into_volume, docker, drop_page_cache, sh
from .run import CAPACITY_KS, Run, kv_sweep, matrix, quick, sha256, ubatch_sweep
from .scenario import Scenario, measure
from .plot import plot
from .report import write_summary
from .servers import Server, servers
from .workload import CHAT_TEMPLATE_KWARGS

HERE = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".cache" / "slm-bench"
RESULTS = HERE / "results"
QWEN35_GGUF = Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf"
QWEN06_GGUF_URL = "https://huggingface.co/second-state/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"
QWEN06_SAFETENSORS = "Qwen/Qwen3-0.6B"
LLAMA_CPP_README_URL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/3aac6b7107c80316abaf2920ec48f579485fca27/tools/server/README.md"


def download(url: str, dest: Path):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fSL", "--retry", "5", "-C", "-", "-o", str(dest), url], check=True)


def build(args):
    """Builds the slm-engine adapter image from this worktree, so a change to the engine is one build away from a run.
    A server with a platform is built for it with buildx (the engine's AVX2 kernels are x86_64, so it runs as a
    linux/amd64 image through Rosetta); the build stage then runs under emulation and is slow the first time."""
    root = HERE.parent
    dockerfile = str(root / "benchmark/server/Dockerfile")
    platforms_of: dict[str, set[str | None]] = {}
    for s in servers(args.vllm_tag).values():
        if s.framework == "slm":
            platforms_of.setdefault(s.image, set()).add(s.platform)
    for image, platforms in platforms_of.items():
        for platform in sorted(p for p in platforms if p):
            docker("buildx", "build", "--platform", platform, "-t", image, "--load", "-f", dockerfile, str(root), timeout=7200)
            print(f"built {image} for {platform}")
        if all(p is None for p in platforms):
            print(docker("build", "-q", "-t", image, "-f", dockerfile, str(root), timeout=3600))


def prepare(args):
    CACHE.mkdir(parents=True, exist_ok=True)
    q06 = CACHE / "Qwen3-0.6B-Q4_K_M.gguf"
    download(QWEN06_GGUF_URL, q06)
    copy_into_volume(QWEN35_GGUF)
    copy_into_volume(q06)
    if args.safetensors:
        dest = CACHE / "Qwen3-0.6B"
        if not (dest / "model.safetensors").exists():
            subprocess.run(["hf", "download", QWEN06_SAFETENSORS, "--local-dir", str(dest)], check=True)
        copy_into_volume(dest)
    docker("run", "--rm", "-v", "slm-bench-models:/m", "alpine", "sh", "-c", "ls -la /m; du -sh /m/*")


def corpus(args):
    readme = CACHE / "llama.cpp-server-README.md"
    download(LLAMA_CPP_README_URL, readme)
    parts = []
    for path in (HERE.parent / "AGENTS.md", HERE.parent / "README.md", readme):
        parts.append(prompts.prose(path.read_text()))
    header = "Benchmark corpus: prose from the slm-engine AGENTS.md and README, then the llama.cpp server README (MIT license).\n\n"
    (HERE / "prompts").mkdir(exist_ok=True)
    (HERE / "prompts" / "corpus.txt").write_text(header + "\n\n".join(parts))
    text = (HERE / "prompts" / "corpus.txt").read_text()
    print(f"corpus.txt: {len(text)} characters")


def start_llama(runner, server, conc=1):
    drop_page_cache()
    runner.start(f"slm-bench-{server.key}", server.image, server.command(conc), server.env(), server.port)


async def probe(args):
    all_servers = servers(args.vllm_tag)
    runner = DockerRunner(args.cpus, args.memory)
    server = all_servers["llamacpp-qwen35"]
    base = f"http://127.0.0.1:{server.port}"
    findings = {"chat_template_kwargs": CHAT_TEMPLATE_KWARGS}
    for kv in ("q8_0", "q4_0"):
        from dataclasses import replace

        start_llama(runner, replace(server, kv=kv))
        name = f"slm-bench-{server.key}"
        t0 = time.perf_counter()
        for _ in range(3600):
            if runner.running(name) is False:
                break
            try:
                if httpx.get(f"{base}/health", timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
        findings[f"start_kv_{kv}"] = {"load_s": round(time.perf_counter() - t0, 2), "cgroup": runner.cgroup(name)}
        runner.start_sampler(name)
        await asyncio.sleep(1.5)
        findings["samples"] = len(runner.stop_sampler(name))
        findings["image_entry"] = docker("image", "inspect", server.image, "--format", "{{json .Config.Entrypoint}} {{json .Config.Cmd}}")
        toks = httpx.post(f"{base}/tokenize", json={"content": "Hello, world!", "add_special": False}).json()
        back = httpx.post(f"{base}/detokenize", json={"tokens": toks["tokens"]}).json()
        findings["tokenize_roundtrip"] = {"tokens": toks, "content": back}
        body = {
            "model": server.model_name,
            "messages": [{"role": "user", "content": "Say hi."}],
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
            "max_tokens": 8,
            "stream": False,
            "cache_prompt": True,
        }
        r = httpx.post(f"{base}/v1/chat/completions", json=body, timeout=600)
        findings["chat_nonstream_keys"] = sorted(r.json().keys())
        findings["chat_usage"] = r.json().get("usage")
        findings["chat_timings"] = r.json().get("timings")
        log, _ = runner.stop(name)
        findings[f"log_tail_kv_{kv}"] = [line for line in log.splitlines() if any(k in line.lower() for k in ("kv", "buffer", "mlock", "mmap", "error", "warn", "load", "n_ctx", "type"))][-25:]
    print(json.dumps(findings, indent=1, default=str))


def cut_prompts(args):
    all_servers = servers(args.vllm_tag)
    runner = DockerRunner(args.cpus)
    server = all_servers["llamacpp-qwen35"]
    start_llama(runner, server)
    base = f"http://127.0.0.1:{server.port}"
    try:
        for _ in range(3600):
            try:
                if httpx.get(f"{base}/health", timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        built = prompts.build(base)
        print({k: len(v) for k, v in built["lengths"].items()}, [len(p) for p in built["capacity"]])
    finally:
        runner.stop(f"slm-bench-{server.key}")


async def run_scenarios(args, scenarios: list[Scenario], run: Run):
    prefixes = prompts.load()
    for i, sc in enumerate(scenarios, start=1):
        print(f"[{i}/{len(scenarios)}] {sc.id} ...", flush=True)
        t = time.perf_counter()
        cpus = sc.server.cpus or run.cpus
        result = await measure(DockerRunner(cpus, sc.server.memory, sc.server.platform), sc, prefixes, cpus)
        run.note_image(sc.server)
        run.add(result)
        r = result[0]
        if "error" in r:
            print(f"  FAILED after {r['n_requests']} requests, killed for memory: {r.get('oom_killed')} ({r['error'][:160]})", flush=True)
        else:
            g = r["requests"]
            ttft = {k: round(v["ttft_ms"]["median"] / 1e3, 3) for k, v in g.items()}
            tpot = {k: round(v["tpot_ms"]["median"], 1) for k, v in g.items()}
            print(f"  load {r['load_s']:.1f}s ttft {ttft} tpot {tpot} mem after load {r['memory']['after_load'] / 2**20:.0f} MiB peak {r['memory']['peak_sampled'] / 2**20:.0f} MiB cores {r['cores_used']:.2f} evaluated {r['prompt_evaluated_total']} of {r['prompt_tokens_total']} took {time.perf_counter() - t:.0f}s", flush=True)


def mlflow(args):
    from .mlflow_log import index

    print(f"{index(Path(args.run_dir))} server starts indexed")


def main():
    p = argparse.ArgumentParser(prog="slm-bench")
    p.add_argument("--cpus", type=int, default=2)
    p.add_argument("--vllm-tag", default="v0.36.0")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("--safetensors", action="store_true")
    s.set_defaults(fn=prepare)

    s = sub.add_parser("corpus")
    s.set_defaults(fn=corpus)

    s = sub.add_parser("probe")
    s.set_defaults(fn=probe)

    s = sub.add_parser("prompts")
    s.set_defaults(fn=cut_prompts)

    s = sub.add_parser("pilot")
    s.add_argument("--server", default="llamacpp-qwen35")
    s.add_argument("--batched-tokens", type=int, default=None, help="vLLM: cap the tokens batched in one step")
    s.add_argument("--eager", action="store_true", help="vLLM: skip the compile warm-up")
    s.add_argument("--length", type=int, default=1024)
    s.add_argument("--conc", type=int, default=1)
    s.set_defaults(fn=pilot)

    s = sub.add_parser("mlflow")
    s.add_argument("run_dir")
    s.set_defaults(fn=mlflow)

    s = sub.add_parser("build")
    s.set_defaults(fn=build)

    s = sub.add_parser("plot")
    s.add_argument("run_dirs", nargs="+", help="one or more results directories, plotted together")
    s.add_argument("--out", default=None, help="where the graphs go (default: graphs/ of the last directory)")
    s.set_defaults(fn=lambda a: print("\n".join(str(p) for p in plot([Path(d) for d in a.run_dirs], Path(a.out) if a.out else Path(a.run_dirs[-1]) / "graphs"))))

    s = sub.add_parser("report")
    s.add_argument("run_dir")
    s.set_defaults(fn=lambda a: print(write_summary(Path(a.run_dir))))

    s = sub.add_parser("fit")
    s.add_argument("--servers", default="llamacpp-qwen35,llamacpp-qwen06")
    s.add_argument("--variants", default="none,mmap,mmaplock")
    s.add_argument("--length", type=int, default=1024)
    s.add_argument("--conc", type=int, default=1)
    s.set_defaults(fn=fit)


    s = sub.add_parser("capacity")
    s.add_argument("--servers", default="llamacpp-qwen35,llamacpp-qwen35-free,llamacpp-qwen06,llamacpp-qwen06-free,vllm-qwen06")
    s.set_defaults(fn=capacity)

    s = sub.add_parser("merge")
    s.add_argument("src")
    s.add_argument("dst")
    s.set_defaults(fn=merge)

    s = sub.add_parser("run")
    s.add_argument("--servers", default="llamacpp-qwen35,llamacpp-qwen06")
    s.add_argument("--reps", type=int, default=2)
    s.add_argument("--vllm-reps", type=int, default=1)
    s.add_argument("--skip-matrix", action="store_true")
    s.add_argument("--sweeps", action="store_true", help="key/value cache type sweep and ubatch (reuse granularity) sweep on the llama.cpp servers")
    s.add_argument("--quick", action="store_true", help="the short matrix (256 and 1,024 tokens, 1 and 2 slots, the control) for every server")
    s.set_defaults(fn=run_matrix)

    args = p.parse_args()
    fn = args.fn
    out = fn(args)
    if asyncio.iscoroutine(out):
        asyncio.run(out)


LOAD_VARIANTS = {
    "none": dict(load_mode="none", repack=True),
    "mmap": dict(load_mode="mmap", repack=True),
    "mmaplock": dict(load_mode="mmap+mlock", repack=False),
}


def fit(args):
    """llama.cpp's ways of holding the weights, on both models, at the largest cell: what fits and what is fastest."""
    from dataclasses import replace

    out = []
    for key in args.servers.split(","):
        base = servers(args.vllm_tag)[key]
        for variant in args.variants.split(","):
            out.append(Scenario(replace(base, key=f"{base.key}-{variant}", **LOAD_VARIANTS[variant]), "main", args.length, args.conc, True, 1))
    return run_scenarios(args, out, Run(RESULTS, args.cpus))


def pilot(args):
    from dataclasses import replace

    server = servers(args.vllm_tag)[args.server]
    if args.batched_tokens:
        server = replace(server, batched_tokens=args.batched_tokens)
    if args.eager:
        server = replace(server, eager=True)
    return run_scenarios(args, [Scenario(server, "main", args.length, args.conc, True, 1)], Run(RESULTS, args.cpus))


def capacity(args):
    chosen = [servers(args.vllm_tag)[k] for k in args.servers.split(",")]
    plan = [Scenario(sv, "capacity", 1024, 1, True, 1, k=k) for sv in chosen for k in CAPACITY_KS]
    return run_scenarios(args, plan, Run(RESULTS, args.cpus))


def merge(args):
    """Folds the scenarios of one results directory into another, replacing those with the same id."""
    src, dst = Path(args.src), Path(args.dst)
    keep = [json.loads(line) for line in (dst / "scenarios.jsonl").open()]
    new = [json.loads(line) for line in (src / "scenarios.jsonl").open()]
    ids = {r["id"] for r in new}
    keep = [r for r in keep if r["id"] not in ids] + new
    (dst / "scenarios.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
    reqs = [json.loads(line) for line in (dst / "requests.jsonl").open()]
    reqs = [r for r in reqs if r["scenario"] not in ids] + [json.loads(line) for line in (src / "requests.jsonl").open()]
    (dst / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    for f in src.iterdir():
        if f.is_file() and f.name not in ("meta.json", "scenarios.jsonl", "requests.jsonl"):
            (dst / f.name).write_bytes(f.read_bytes())
    meta = json.loads((dst / "meta.json").read_text())
    meta["merged_from"] = meta.get("merged_from", []) + [json.loads((src / "meta.json").read_text())["run_id"]]
    (dst / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(new)} scenarios merged into {dst}")


def run_matrix(args):
    all_servers = servers(args.vllm_tag)
    chosen = [all_servers[k] for k in args.servers.split(",")]
    reps = {**{s.key: args.reps for s in chosen}, **{s.key: args.vllm_reps for s in chosen if s.framework == "vllm"}}
    plan = [] if args.skip_matrix else [sc for s in chosen for sc in (quick(s) if args.quick else matrix(s, reps[s.key]))]
    if args.sweeps:
        for s in chosen:
            if s.framework == "llamacpp" and s.memory == "1g":
                plan += kv_sweep(s) + ubatch_sweep(s)
    return run_scenarios(args, plan, Run(RESULTS, args.cpus))


if __name__ == "__main__":
    main()
