"""A run: one results directory with its provenance, the matrix of scenarios, and how each scenario's files are laid out.

results/<run id>/
  meta.json            host, Docker VM, git revision, image digests, model files with sha256
  scenarios.jsonl      one line per server start (aggregated)
  requests.jsonl       one line per request
  <scenario>.json | .requests.json | .samples.csv | .prom | .log   per scenario, in full
  summary.md, summary.csv, graphs/*.png                               written by report.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

from .runner import docker, image_digest, sh
from .scenario import Scenario, measure, write_artifacts

LENGTHS = (256, 1024, 2048)
CONCURRENCIES = (1, 2, 4)
CAPACITY_KS = (2, 4, 8)
KV_DTYPES = ("f16", "q8_0", "q4_0")


class Run:
    def __init__(self, results: Path, cpus: int):
        self.id = time.strftime("%Y%m%dT%H%M%S")
        self.dir = results / self.id
        self.dir.mkdir(parents=True)
        self.cpus = cpus
        self.meta = {"run_id": self.id, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": host_info(), "cpus": cpus, "git": git_info()}
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1) + "\n")

    def note_image(self, server):
        images = self.meta.setdefault("images", {})
        if server.image not in images:
            images[server.image] = image_digest(server.image)
            (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1) + "\n")

    def add(self, result):
        record, requests, samples, metrics_text, log = result
        write_artifacts(self.dir, record, requests, samples, metrics_text, log)
        with (self.dir / "scenarios.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        with (self.dir / "requests.jsonl").open("a") as f:
            for r in requests:
                f.write(json.dumps({**r, "scenario": record["id"]}) + "\n")
        self.meta.setdefault("scenarios", []).append(record["id"])
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1) + "\n")


def matrix(server, reps: int = 2) -> list[Scenario]:
    out = []
    for length in LENGTHS:
        for conc in CONCURRENCIES:
            for rep in range(1, reps + 1):
                out.append(Scenario(server, "main", length, conc, True, rep))
    out.append(Scenario(server, "control", 1024, 1, False, 1))
    for k in CAPACITY_KS:
        out.append(Scenario(server, "capacity", 1024, 1, True, 1, k=k))
    return out


def quick(server) -> list[Scenario]:
    """A short first pass for a slow server: the two shorter prompts, one and two slots, and the control."""
    out = [Scenario(server, "main", length, conc, True, 1) for length in (256, 1024) for conc in (1, 2)]
    out.append(Scenario(server, "control", 1024, 1, False, 1))
    return out


def kv_sweep(server) -> list[Scenario]:
    """The key/value cache types on a 2,048-token prompt with one slot, so the three can be compared without the
    four-slot pod cells being killed; the same prompts serve every type, so the greedy answers can be compared too."""
    from dataclasses import replace

    return [Scenario(replace(server, kv=kv), "kv", 2048, 1, True, 1) for kv in KV_DTYPES]


UBATCHES = (512, 128, 64)


def ubatch_sweep(server) -> list[Scenario]:
    """How far a cached prompt is reused: llama.cpp reuses up to the last ubatch boundary of the recurrent state."""
    from dataclasses import replace

    return [Scenario(replace(server, ubatch=ub), "ubatch", 1024, 1, True, 1) for ub in UBATCHES]


def host_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}
    if platform.system() == "Darwin":
        info["cpu"] = sh(["sysctl", "-n", "machdep.cpu.brand_string"]).stdout.strip()
        info["memory_bytes"] = int(sh(["sysctl", "-n", "hw.memsize"]).stdout)
    info["docker"] = docker("version", "--format", "{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}")
    info["docker_vm"] = docker("info", "--format", "NCPU={{.NCPU}} MemTotal={{.MemTotal}} Kernel={{.KernelVersion}}")
    return info


def git_info() -> dict:
    root = Path(__file__).resolve().parent.parent.parent
    rev = sh(["git", "-C", str(root), "rev-parse", "HEAD"]).stdout.strip()
    branch = sh(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
    return {"rev": rev, "branch": branch}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
