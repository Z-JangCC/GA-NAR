"""Run the planned representative settings with mandatory paired warm starts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


SETTINGS = (
    ("ieee118_acpf", "relu"),
    ("kuramoto64", "relu"),
    ("nonlinear_heat_fem", "softplus"),
)
SEEDS = (0, 1, 2)
STATUS = "E06_H7_REPRESENTATIVE_EXPLORATORY_NOT_PAPER_FAITHFUL"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jobs() -> list[tuple[str, str, str, int]]:
    return [(system, activation, method, seed)
            for system, activation in SETTINGS
            for method in (f"pm_{activation}", f"generic_geometry_{activation}",
                           f"ganar_{activation}")
            for seed in SEEDS]


def run_one(source: Path, output: Path, job: tuple[str, str, str, int], gpu: int,
            epochs: int) -> dict:
    system, activation, method, seed = job
    run_dir = output / "results" / system / method / str(seed)
    metrics_path, checkpoint_path = run_dir / "metrics.json", run_dir / "checkpoint.pt"
    warm_path = source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
    if not warm_path.is_file():
        raise FileNotFoundError(f"paired anchor checkpoint is missing: {warm_path}")
    warm_sha = sha(warm_path)
    if metrics_path.exists() and checkpoint_path.exists():
        prior = json.loads(metrics_path.read_text())
        if (prior["system"], prior["model"], int(prior["seed"])) != (system, method, seed):
            raise ValueError(f"existing E06 run does not match its job: {run_dir}")
        return {"system": system, "activation": activation, "method": method, "seed": seed,
                "gpu": gpu, "status": "REUSED_EXISTING_ARTIFACT",
                "warm_checkpoint_sha256": warm_sha,
                "metrics_sha256": sha(metrics_path), "checkpoint_sha256": sha(checkpoint_path)}
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    command = [sys.executable, "-m", "ganar_lw_independent.run_one",
               "--system", system, "--model", method, "--seed", str(seed),
               "--epochs", str(epochs), "--device", f"cuda:{gpu}",
               "--output-root", str(output)]
    completed = subprocess.run(command, cwd=source, env=environment,
                               text=True, capture_output=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "launcher.log"
    log_path.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
    if completed.returncode or not metrics_path.is_file() or not checkpoint_path.is_file():
        return {"system": system, "activation": activation, "method": method,
                "seed": seed, "gpu": gpu, "status": "FAILED",
                "returncode": completed.returncode, "log": str(log_path)}
    metrics = json.loads(metrics_path.read_text())
    if (metrics["system"] != system or metrics["model"] != method or
            int(metrics["seed"]) != seed or metrics["status"] != "completed"):
        raise ValueError(f"new E06 run has inconsistent metadata: {metrics_path}")
    return {"system": system, "activation": activation, "method": method,
            "seed": seed, "gpu": gpu, "status": STATUS,
            "warm_checkpoint_sha256": warm_sha,
            "metrics_sha256": sha(metrics_path),
            "checkpoint_sha256": sha(checkpoint_path), "log": str(log_path)}


def run_gpu_jobs(source: Path, output: Path, scheduled: list[tuple[str, str, str, int]],
                 gpu: int, epochs: int) -> list[dict]:
    completed = []
    for job in scheduled:
        row = run_one(source, output, job, gpu, epochs)
        completed.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    return completed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", default="1,2,3,4,7")
    parser.add_argument("--epochs", type=int, default=400)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.out.resolve()
    if not (source / "ganar_lw_independent/run_one.py").is_file():
        raise FileNotFoundError("H7 release source is incomplete")
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("at least one GPU is required")
    scheduled = jobs()
    rows = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = {pool.submit(run_gpu_jobs, source, output,
                               scheduled[index::len(gpus)], gpu, args.epochs): gpu
                   for index, gpu in enumerate(gpus)}
        for future in as_completed(futures):
            rows.extend(future.result())
    rows.sort(key=lambda row: (row["system"], row["method"], row["seed"]))
    failed = sum(row["status"] == "FAILED" for row in rows)
    report = {"status": STATUS if failed == 0 else "E06_H7_REPRESENTATIVE_PARTIAL_FAILURE",
              "jobs": len(rows), "failed": failed,
              "settings": [{"system": system, "activation": activation}
                           for system, activation in SETTINGS],
              "seeds": list(SEEDS), "epochs": args.epochs,
              "source_root": str(source),
              "source_code_sha256": sha(source / "ganar_lw_independent/run_one.py"),
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "scope": "Representative H7 release protocol with required seed-matched PM anchor checkpoints. Legacy anchor-only correction and unmatched parameter counts remain separate from the submitted layer-wise method.",
              "rows": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "failed": failed}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
