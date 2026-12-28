"""Schedule the two capacity-matched H7 controls across independent GPUs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


SETTINGS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
            ("nonlinear_heat_fem", "softplus"))
MODES = ("capacity", "generic")
SEEDS = (0, 1, 2)
STATUS = "E06_18_CAPACITY_MATCHED_CONTROLS_EXPLORATORY_COMPLETE"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_one(source: Path, output: Path, job: tuple[str, str, str, int],
            gpu: int, epochs: int) -> dict:
    system, activation, mode, seed = job
    method = f"{mode}_matched_{activation}"
    run_dir = output / system / method / str(seed)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        if (metrics["status"] != "E06_CAPACITY_MATCHED_CONTROL_EXPLORATORY_NOT_PAPER_FAITHFUL" or
                metrics["checkpoint_sha256"] != sha(run_dir / "checkpoint.pt") or
                metrics["vectors_sha256"] != sha(run_dir / "predictions_test.npz")):
            raise ValueError(f"E06 matched control cannot be reused: {run_dir}")
        return {"system": system, "activation": activation, "mode": mode,
                "seed": seed, "gpu": gpu, "status": "REUSED_VERIFIED_ARTIFACT",
                "metrics_sha256": sha(metrics_path)}
    env = os.environ.copy()
    env["PYTHONPATH"] = ":".join((str(source), str(source.parents[0] / "ganar_reproducibility_previous_public14/src"),
                                    str(source.parents[0] / "Rebuttal/ga_nar_rebuttal")))
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    command = [sys.executable, "-m", "rebuttal.train_e06_matched_control",
               "--source", str(source), "--out", str(output), "--system", system,
               "--mode", mode, "--seed", str(seed), "--epochs", str(epochs),
               "--device", f"cuda:{gpu}"]
    completed = subprocess.run(command, cwd=source, env=env,
                               text=True, capture_output=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "launcher.log"
    log_path.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
    if completed.returncode or not metrics_path.is_file():
        return {"system": system, "activation": activation, "mode": mode,
                "seed": seed, "gpu": gpu, "status": "FAILED",
                "returncode": completed.returncode, "log": str(log_path)}
    metrics = json.loads(metrics_path.read_text())
    return {"system": system, "activation": activation, "mode": mode,
            "seed": seed, "gpu": gpu,
            "status": metrics["status"], "metrics_sha256": sha(metrics_path),
            "checkpoint_sha256": metrics["checkpoint_sha256"],
            "vectors_sha256": metrics["vectors_sha256"],
            "log": str(log_path)}


def run_gpu(source: Path, output: Path, jobs: list[tuple[str, str, str, int]],
            gpu: int, epochs: int) -> list[dict]:
    rows = []
    for job in jobs:
        row = run_one(source, output, job, gpu, epochs)
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", default="1,2,3,4,7")
    parser.add_argument("--epochs", type=int, default=400)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.out.resolve()
    gpus = [int(item) for item in args.gpus.split(",") if item.strip()]
    if not gpus or args.epochs != 400:
        raise ValueError("registered E06 controls require CUDA devices and 400 epochs")
    jobs = [(system, activation, mode, seed) for system, activation in SETTINGS
            for mode in MODES for seed in SEEDS]
    rows = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = {pool.submit(run_gpu, source, output, jobs[index::len(gpus)],
                               gpu, args.epochs): gpu
                   for index, gpu in enumerate(gpus)}
        for future in as_completed(futures):
            rows.extend(future.result())
    rows.sort(key=lambda row: (row["system"], row["mode"], row["seed"]))
    failed = sum(row["status"] == "FAILED" for row in rows)
    report = {"status": STATUS if failed == 0 else "E06_MATCHED_CONTROLS_PARTIAL_FAILURE",
              "jobs": len(rows), "failed": failed,
              "settings": [{"system": system, "activation": activation}
                           for system, activation in SETTINGS],
              "modes": list(MODES), "seeds": list(SEEDS),
              "epochs": args.epochs, "source_root": str(source),
              "source_code_sha256": sha(source / "ganar_lw_independent/run_one.py"),
              "trainer_code_sha256": sha(source.parents[0] / "Rebuttal/ga_nar_rebuttal/rebuttal/train_e06_matched_control.py"),
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "scope": "Two registered H7 capacity-matched controls, each with seed-matched PM anchors, fixed training budget and both MSE and physical residual endpoints. Legacy adapter is not the submitted layer-wise method.",
              "rows": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "failed": failed}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
