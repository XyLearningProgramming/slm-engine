"""Compare native AVX2 servers under the two-CPU, 1 GiB deployment limits."""

import argparse
import asyncio
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from . import prompts
from .memory import probe
from .run import LENGTHS, Run, sha256
from .runner import DockerRunner
from .scenario import Scenario, measure
from .servers import servers

HERE = Path(__file__).resolve().parent.parent
MODEL_SHA256 = "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"


def plan(engine_image):
    profiles = servers("")
    engine = replace(profiles["slm-qwen35-x86-q4"], image=engine_image)
    control = replace(profiles["slm-qwen35-x86"], image=engine_image)
    llama = replace(profiles["llamacpp-qwen35-x86"], image="slm-bench/llama.cpp:b13880-avx2")
    # Alternate the order in each pair. Repeat the single-stream comparison.
    for rep in (1, 2, 3):
        for i, length in enumerate(LENGTHS):
            for server in ((engine, llama) if (rep + i) % 2 else (llama, engine)):
                yield Scenario(server, "main", length, 1, True, rep)
    for length in LENGTHS:
        yield Scenario(control, "main", length, 1, True, 1)
        for slots in (2, 4):
            for server in (engine, llama):
                yield Scenario(server, "main", length, slots, True, 1)


def cpu_pair(value: str) -> str:
    """Return the two CPUs in the kernel's cpuset format, including adjacent IDs."""
    a, b = sorted(int(cpu) for cpu in value.split(","))
    if a < 0 or a == b:
        raise ValueError("Choose two distinct Linux CPU IDs")
    siblings = [Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()
                for cpu in (a, b)]
    if siblings[0] == siblings[1]:
        raise ValueError("Choose CPU IDs on separate physical cores")
    return f"{a}-{b}" if b == a + 1 else f"{a},{b}"


async def run(model: Path, cpuset: str, engine_image: str):
    cpuset = cpu_pair(cpuset)
    if sha256(model) != MODEL_SHA256:
        raise ValueError("Expected the pinned Qwen3.5-0.8B Q4_K_M GGUF")
    prefixes = prompts.load()
    scenarios = list(plan(engine_image))
    with tempfile.TemporaryDirectory() as tmp:
        private = Path(tmp) / scenarios[0].server.model
        shutil.copyfile(model, private)
        results = Run(HERE / "results", cpus=2)
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
        results.meta["host"]["cpu"] = cpu
        results.meta.update(cpuset=cpuset, isa="AVX2", model_sha256=MODEL_SHA256,
                            file_cache="POSIX_FADV_DONTNEED on a private copy before each start")
        runner = DockerRunner(2, "1g", "linux/amd64", model_file=private, cpuset=cpuset)
        print(results.dir, flush=True)
        for i, scenario in enumerate(scenarios, 1):
            results.note_image(scenario.server)
            print(f"[{i}/{len(scenarios)}] {scenario.id}", flush=True)
            result = await measure(runner, scenario, prefixes, 2)
            results.add(result)
            record, requests, _, _, log = result
            if "limits" not in record:
                raise RuntimeError(record.get("error", "Missing cgroup limits"))
            limits = record["limits"]
            if (limits["memory_max"] != 1 << 30 or limits["swap_max"] != 0 or limits["cpuset"] != cpuset
                    or limits["cpu_max"] != "200000 100000"):
                raise RuntimeError(f"Unexpected cgroup limits {limits}")
            if scenario.server.framework == "llamacpp" and limits["ggml_backends"] != ["libggml-cpu-haswell.so"]:
                raise RuntimeError("Could not verify llama.cpp Haswell backend")
            if scenario.server.framework == "slm" and "kernels avx2" not in log:
                raise RuntimeError("Could not verify slm-engine AVX2 kernels")
            if record.get("oom_killed"):
                print("Out of memory", flush=True)
                continue
            if record.get("error") or record["errors"]:
                raise RuntimeError(record.get("error") or [r["error"] for r in requests if "error" in r])
            if any(r["output_tokens"] != scenario.max_tokens for r in requests):
                raise RuntimeError("Incomplete output in a fixed-length benchmark")
            print([round(r["ttft_ms"]) for r in requests], round(record["memory"]["peak_cgroup"] / 2**20), "MiB", flush=True)

        example = next(s for s in scenarios if s.server.key == "slm-qwen35-x86-q4" and s.length == 1024)
        await probe(runner, example, prefixes, results.dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--cpuset", required=True, help="Two Linux CPU IDs on separate physical cores, e.g. 2,4")
    parser.add_argument("--engine-image", required=True)
    args = parser.parse_args()
    asyncio.run(run(args.model, args.cpuset, args.engine_image))
