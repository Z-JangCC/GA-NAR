"""Execute the fixed six-cell Heat/ReLU physical-loss diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


EXPERIMENT = "ABOK_Q1_RELU_PHYSICS_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(workspace: Path, config_path: Path) -> tuple[dict, list[dict]]:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q1_RELU_PHYSICS_FACTORIAL_V1" or
            config["system"] != "nonlinear_heat_fem" or
            config["model"] != "ganar_relu" or
            config["seeds"] != [0, 1, 2] or
            config["physics_weights"] != [0.0, 10.0] or
            config["rho_loss_weight"] != 0 or config["pi_loss_weight"] != 0 or
            config["epochs"] != 400 or config["test_used_for_selection"] or
            config["historical_command_proven"] or config["paper_faithful_result"]):
        raise ValueError("Q1 ReLU physical-loss diagnostic lock changed")
    release = workspace / config["source_release"]
    required = [release / "ganar_lw_independent/run_one.py",
                release / "ganar_lw_independent/training/trainer.py",
                release / "data_store/processed/nonlinear_heat_fem/dataset.npz",
                release / "data_store/geometry/nonlinear_heat_fem/geometry.npz"]
    required += [release / "ganar_lw_independent/results/nonlinear_heat_fem/pm_relu" /
                 str(seed) / "checkpoint.pt" for seed in config["seeds"]]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("Q1 ReLU source release is incomplete")
    jobs = [{"physics_weight": weight, "seed": seed,
             "initialization_seed": 20261109 + seed}
            for weight in config["physics_weights"] for seed in config["seeds"]]
    return config, jobs


def execute_one(workspace: Path, config: dict, config_path: Path,
                run_root: Path, job: dict, device: str) -> dict:
    weight, seed = job["physics_weight"], job["seed"]
    branch = "weight_0" if weight == 0 else "weight_10"
    out = run_root / EXPERIMENT / branch / str(seed)
    metrics_path = out / "results/nonlinear_heat_fem/ganar_relu" / str(seed) / "metrics.json"
    if metrics_path.exists():
        raise FileExistsError(f"Q1 diagnostic output already exists: {metrics_path}")
    out.mkdir(parents=True, exist_ok=True)
    release = workspace / config["source_release"]
    code = f"""
import torch
from ganar_lw_independent.run_one import run
torch.manual_seed({job['initialization_seed']})
run('nonlinear_heat_fem', 'ganar_relu', {seed}, epochs=400,
    lambda_rho=0.0, lambda_pi=0.0, root={str(release)!r},
    device={device!r}, physics_weight={weight!r},
    output_root={str(out)!r}, gamma_init=-8.0,
    anchor_features=False, ridge_adapter=True)
"""
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(release), "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    completed = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                               env=env, capture_output=True, text=True)
    log = out / "launcher.log"
    log.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
    if completed.returncode != 0 or not metrics_path.is_file():
        return {"branch": branch, "seed": seed, "status": "FAILED",
                "returncode": completed.returncode, "log": str(log)}
    metrics = json.loads(metrics_path.read_text())
    lock = {"config_sha256": sha(config_path),
            "release_runner_sha256": sha(release / "ganar_lw_independent/run_one.py"),
            "release_trainer_sha256": sha(release / "ganar_lw_independent/training/trainer.py"),
            "dataset_sha256": metrics["data_manifest"]["dataset_sha256"],
            "geometry_sha256": metrics["data_manifest"]["geometry_sha256"],
            "physics_weight": weight, "training_seed": seed,
            "initialization_seed": job["initialization_seed"],
            "checkpoint_sha256": sha(metrics_path.with_name("checkpoint.pt")),
            "metrics_sha256": sha(metrics_path),
            "device": device, "test_used_for_selection": False}
    (out / "source_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    return {"branch": branch, "seed": seed, "status": "COMPLETED",
            "mse_std": metrics["mse_std"], "best_val": metrics["best_val"],
            "best_epoch": metrics["best_epoch"],
            "metrics_sha256": sha(metrics_path),
            "checkpoint_sha256": lock["checkpoint_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:0,cuda:5,cuda:6")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    config, jobs = prepare(workspace, config_path)
    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    if not devices or args.workers < 1:
        raise ValueError("at least one device and worker are required")
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "jobs": jobs,
                          "devices": devices, "config_sha256": sha(config_path),
                          "output": str(out / EXPERIMENT)}, indent=2))
        return
    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(devices))) as pool:
        futures = {pool.submit(execute_one, workspace, config, config_path, out,
                               job, devices[index % len(devices)]): job
                   for index, job in enumerate(jobs)}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda row: (row["branch"], row["seed"]))
    failures = [row for row in results if row["status"] != "COMPLETED"]
    summary = {"status": "PASS_RELU_PHYSICS_FACTORIAL_DIAGNOSTIC"
               if not failures else "PARTIAL_FAILURE",
               "protocol_id": config["protocol_id"], "jobs": len(results),
               "results": results, "failures": failures,
               "config_sha256": sha(config_path),
               "test_used_for_selection": False,
               "historical_command_proven": False,
               "paper_faithful_result": False}
    summary_path = out / EXPERIMENT / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
