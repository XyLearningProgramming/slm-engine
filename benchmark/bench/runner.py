"""Docker side of the harness: the model volume, the page cache, one server container at a time and its cgroup samples.

Every scenario starts a fresh container, so a scenario's numbers describe one server start, as a pod start does.
The Docker Desktop profile uses a volume and clears the VM page cache. Native Linux can instead drop only
the pages of a private model copy, which charges mapped weights to the new container without flushing the host.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

VOLUME = "slm-bench-models"
MODELS = "/models"
SAMPLE_SCRIPT = """while :; do
  printf '%s %s %s %s %s\\n' \\
    "$(date +%s%N)" \\
    "$(cat /sys/fs/cgroup/memory.current)" \\
    "$(grep '^anon ' /sys/fs/cgroup/memory.stat | cut -d' ' -f2)" \\
    "$(grep '^file ' /sys/fs/cgroup/memory.stat | cut -d' ' -f2)" \\
    "$(grep '^usage_usec ' /sys/fs/cgroup/cpu.stat | cut -d' ' -f2)"
  sleep 0.25
done
"""
SAMPLE_LOG = "/tmp/bench-samples.log"


def sh(args, check=True, timeout=900, input=None):
    return subprocess.run(args, check=check, capture_output=True, text=True, timeout=timeout, input=input)


def docker(*args, check=True, timeout=900):
    p = sh(["docker", *args], check=False, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)}: {p.stderr.strip()[-2000:]}")
    return p.stdout.strip()


def image_digest(image):
    return docker("image", "inspect", image, "--format", "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}")


def drop_page_cache():
    docker("run", "--rm", "--privileged", "alpine", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches")


def copy_into_volume(src: Path, name: str | None = None):
    """Copies a host file or directory into the model volume unless a file of that name is already there.

    A Hugging Face cache entry is a symlink into its blobs directory, so the real file is what gets mounted."""
    name = name or src.name
    present = docker("run", "--rm", "-v", f"{VOLUME}:/m", "alpine", "sh", "-c", f"test -e /m/{shlex.quote(name)} && echo yes || echo no")
    if present == "yes":
        return
    real = src.resolve()
    flags = ["-r"] if real.is_dir() else []
    docker("run", "--rm", "-v", f"{VOLUME}:/m", "-v", f"{real.parent}:/src:ro", "alpine", "cp", *flags, f"/src/{real.name}", f"/m/{name}")


@dataclass(frozen=True)
class Sample:
    t_ns: int
    mem: int
    anon: int
    file: int
    cpu_usec: int


class DockerRunner:
    def __init__(self, cpus: int, memory: str | None = None, platform: str | None = None, *,
                 model_file: Path | None = None, cpuset: str | None = None):
        self.cpus = cpus
        self.memory = memory
        self.platform = platform
        self.model_file = model_file
        self.cpuset = cpuset

    def prepare_cache(self):
        if self.model_file is None:
            drop_page_cache()
        else:
            with self.model_file.open("rb") as f:
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def start(self, name, image, args, env, port, shm=None):
        docker("rm", "-f", name, check=False)
        cmd = ["run", "-d", "--name", name, "--cpus", str(self.cpus)]
        if self.platform:
            cmd += ["--platform", self.platform]
        if self.memory:
            cmd += ["--memory", self.memory, "--memory-swap", self.memory]
        if self.cpuset:
            cmd += ["--cpuset-cpus", self.cpuset, "--ulimit", "memlock=-1:-1"]
        source = self.model_file.parent if self.model_file else VOLUME
        cmd += ["-v", f"{source}:{MODELS}:ro", "-p", f"127.0.0.1:{port}:{port}"]
        if shm:
            cmd += ["--shm-size", shm]
        for key, value in env.items():
            cmd += ["-e", f"{key}={value}"]
        docker(*cmd, image, *args)

    def exec(self, name, cmd, check=True, timeout=120):
        return sh(["docker", "exec", name, "sh", "-c", cmd], check=check, timeout=timeout).stdout

    def start_sampler(self, name):
        self.exec(name, f"printf '%s' {shlex.quote(SAMPLE_SCRIPT)} > /tmp/bench-sample.sh")
        sh(["docker", "exec", "-d", name, "sh", "-c", f"sh /tmp/bench-sample.sh > {SAMPLE_LOG} 2>&1 & echo $! > /tmp/bench-sample.pid"], check=True)

    def stop_sampler(self, name) -> list[Sample]:
        self.exec(name, "kill $(cat /tmp/bench-sample.pid) 2>/dev/null; true")
        samples = []
        for line in self.exec(name, f"cat {SAMPLE_LOG}").splitlines():
            fields = line.split()
            if len(fields) == 5:
                samples.append(Sample(*map(int, fields)))
        return samples

    def cgroup(self, name) -> dict:
        out = self.exec(name, "cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.current")
        lines = [line for line in out.splitlines() if line.strip()]
        limits = {"cpu_max": lines[0], "memory_max": None if lines[1] == "max" else int(lines[1]), "memory_peak": int(lines[2]), "memory_current": int(lines[3])}

        if self.cpuset:
            cpus, swap = self.exec(name, "cat /sys/fs/cgroup/cpuset.cpus.effective /sys/fs/cgroup/memory.swap.max").splitlines()
            maps = self.exec(name, "cat /proc/1/maps")
            backends = sorted({Path(line.split()[-1]).name for line in maps.splitlines() if "libggml-cpu-" in line})
            limits.update(cpuset=cpus, swap_max=int(swap), ggml_backends=backends)
        return limits

    def logs(self, name) -> str:
        p = subprocess.run(["docker", "logs", name], capture_output=True, text=True)
        return p.stdout + p.stderr

    def running(self, name) -> bool:
        return docker("inspect", name, "--format", "{{.State.Running}}", check=False) == "true"

    def stop(self, name) -> tuple[str, bool]:
        """The container's whole log and whether the kernel killed it for exceeding its memory limit."""
        p = subprocess.run(["docker", "logs", name], capture_output=True, text=True)
        oom = docker("inspect", name, "--format", "{{.State.OOMKilled}}", check=False) == "true"
        docker("rm", "-f", name, check=False)
        return p.stdout + p.stderr, oom
