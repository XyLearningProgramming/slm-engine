"""MLflow Tracking (a SQLite store beside the results) as the browsable index of a results directory: one MLflow run per server start.

The raw files in the results directory are canonical and committed; this index is rebuilt from them with
`slm-bench mlflow <results dir>` whenever needed, so it stays out of git. Params are the launch line and the axes,
metrics are the scenario's aggregates and its memory time series, artifacts are the raw files of the scenario.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

AXES = ("server", "framework", "kind", "length", "conc", "cache", "kv", "dtype", "k", "rep", "max_tokens", "ctx", "memory_limit", "model", "image")
SCALARS = (
    "load_s", "cpu_seconds", "wall_seconds", "cores_used", "out_tokens_per_s_total", "cpu_seconds_per_out_token",
    "prompt_tokens_total", "prompt_evaluated_total", "output_tokens_total", "cache_hit_tokens", "cache_query_tokens",
    "n_requests", "errors", "oom_killed",
)
MEMORY = {"after_load": "memory_after_load_bytes", "peak_sampled": "memory_peak_bytes", "anon_end": "memory_anon_end_bytes", "file_end": "memory_file_end_bytes"}
SERIES = ("memory_current", "anon", "file", "cpu_usage_usec")


def index(run_dir: Path, experiment: str = "slm-bench") -> int:
    mlflow.set_tracking_uri(f"sqlite:///{(run_dir.resolve() / 'mlflow.db')}")
    client = MlflowClient()
    if client.get_experiment_by_name(experiment) is None:
        client.create_experiment(experiment, artifact_location=(run_dir.resolve() / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)
    meta = json.loads((run_dir / "meta.json").read_text())
    scenarios = [json.loads(line) for line in (run_dir / "scenarios.jsonl").open()]
    requests = [json.loads(line) for line in (run_dir / "requests.jsonl").open()]
    for s in scenarios:
        with mlflow.start_run(run_name=s["id"]) as run:
            sid = s["id"]
            params = [Param(name, str(s[name])) for name in AXES if s.get(name) is not None]
            params += [Param("flags", " ".join(s.get("flags") or [])), Param("env", json.dumps(s.get("env") or {})),
                       Param("limits", json.dumps(s.get("limits") or {})), Param("run_id", meta["run_id"])]
            tags = [RunTag("image_digest", meta.get("images", {}).get(s.get("image", ""), "")),
                    RunTag("host", json.dumps(meta.get("host", {}))), RunTag("git_rev", meta.get("git", {}).get("rev", ""))]
            if s.get("error"):
                tags.append(RunTag("error", s["error"][:2500]))
            metrics = {name: float(s[name]) for name in SCALARS if isinstance(s.get(name), (int, float))}
            for key, name in MEMORY.items():
                if isinstance(s.get("memory", {}).get(key), (int, float)):
                    metrics[name] = float(s["memory"][key])
            for group, values in (s.get("requests") or {}).items():
                for stat in ("ttft_ms", "tpot_ms", "e2el_ms", "itl_ms"):
                    for agg in ("median", "mean", "p90", "p99"):
                        v = values.get(stat, {}).get(agg)
                        if isinstance(v, (int, float)):
                            metrics[f"{group}_{stat}_{agg}"] = float(v)
                    if values.get("output_tokens"):
                        metrics[f"{group}_output_tokens"] = float(values["output_tokens"])
            reqs = [r for r in requests if r["scenario"] == sid]
            for r in reqs:
                if r.get("prompt_tokens") and r.get("prompt_cached") is not None:
                    metrics.setdefault("reused_tokens_total", 0.0)
                    metrics["reused_tokens_total"] += r["prompt_cached"]
            client.log_batch(run.info.run_id, metrics=[Metric(k, v, 0, int(s["t_start"] * 1000)) for k, v in metrics.items()], params=params, tags=tags)
            samples = list(_samples(run_dir, sid))
            series = []
            t0 = samples[0][0] if samples else 0
            for i, row in enumerate(samples):
                ts = int(row[0] / 1e6)
                for name, value in zip(SERIES, row[1:]):
                    series.append(Metric(f"series_{name}", float(value), i, ts))
            for start in range(0, len(series), 900):
                client.log_batch(run.info.run_id, metrics=series[start : start + 900])
            for suffix in (".json", ".requests.json", ".samples.csv", ".prom", ".log"):
                path = run_dir / f"{sid}{suffix}"
                if path.exists() and path.stat().st_size < 50 << 20:
                    mlflow.log_artifact(str(path))
    return len(scenarios)


def _samples(run_dir: Path, sid: str):
    path = run_dir / f"{sid}.samples.csv"
    if not path.exists():
        return []
    lines = path.read_text().splitlines()[1:]
    for line in lines:
        fields = line.split(",")
        if len(fields) == 5:
            yield [int(x) for x in fields]
