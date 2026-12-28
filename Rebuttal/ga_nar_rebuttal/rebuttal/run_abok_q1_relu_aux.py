"""Complete the fixed Heat/ReLU auxiliary x physics-loss factorial."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rebuttal.run_abok_q1_relu_physics import sha


EXPERIMENT = "ABOK_Q1_RELU_AUX_PHYSICS_V2"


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
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q1_RELU_AUX_PHYSICS_FACTORIAL_V2" or
            config["seeds"] != [0, 1, 2] or
            config["physics_weights"] != [0.0, 10.0] or
            config["new_auxiliary_weights"] != {"rho": 0.5, "pi": 0.5} or
            config["epochs"] != 400 or config["test_used_for_selection"] or
            config["historical_command_proven"] or config["paper_faithful_result"]):
        raise ValueError("Q1 auxiliary x physics diagnostic lock changed")
    previous_path = workspace / "Rebuttal/ga_nar_rebuttal" / config["base_no_aux_matrix"]
    previous = json.loads(previous_path.read_text())
    if (previous["status"] != "PASS_RELU_PHYSICS_FACTORIAL_DIAGNOSTIC" or
            previous["jobs"] != 6 or previous["failures"]):
        raise ValueError("paired no-auxiliary matrix is incomplete")
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if not devices or args.workers < 1:
        raise ValueError("no execution devices")
    jobs = [{"seed": seed, "physics_weight": weight,
             "initialization_seed": 20261109 + seed}
            for weight in config["physics_weights"] for seed in config["seeds"]]
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "jobs": jobs,
                          "config_sha256": sha(config_path),
                          "base_matrix_sha256": sha(previous_path),
                          "devices": devices}, indent=2))
        return
    release = workspace / config["source_release"]

    def execute(job, device):
        seed, weight = job["seed"], job["physics_weight"]
        branch = "aux_0p5_weight_0" if weight == 0 else "aux_0p5_weight_10"
        root = out / EXPERIMENT / branch / str(seed)
        metrics_path = root / "results/nonlinear_heat_fem/ganar_relu" / str(seed) / "metrics.json"
        if metrics_path.exists():
            raise FileExistsError(f"auxiliary Q1 output exists: {metrics_path}")
        root.mkdir(parents=True, exist_ok=True)
        code = f"""
import torch
from ganar_lw_independent.run_one import run
torch.manual_seed({job['initialization_seed']})
run('nonlinear_heat_fem', 'ganar_relu', {seed}, epochs=400,
    lambda_rho=0.5, lambda_pi=0.5, root={str(release)!r},
    device={device!r}, physics_weight={weight!r},
    output_root={str(root)!r}, gamma_init=-8.0,
    anchor_features=False, ridge_adapter=True)
"""
        env = os.environ.copy()
        env.update({"PYTHONPATH": str(release), "PYTHONDONTWRITEBYTECODE": "1",
                    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
        completed = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                                   env=env, capture_output=True, text=True)
        log = root / "launcher.log"
        log.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
        if completed.returncode != 0 or not metrics_path.exists():
            return {"branch": branch, "seed": seed, "status": "FAILED",
                    "returncode": completed.returncode, "log": str(log)}
        metrics = json.loads(metrics_path.read_text())
        lock = {"config_sha256": sha(config_path),
                "base_matrix_sha256": sha(previous_path),
                "dataset_sha256": metrics["data_manifest"]["dataset_sha256"],
                "geometry_sha256": metrics["data_manifest"]["geometry_sha256"],
                "physics_weight": weight, "rho_loss_weight": 0.5,
                "pi_loss_weight": 0.5, "seed": seed,
                "initialization_seed": job["initialization_seed"],
                "checkpoint_sha256": sha(metrics_path.with_name("checkpoint.pt")),
                "metrics_sha256": sha(metrics_path),
                "test_used_for_selection": False}
        (root / "source_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
        return {"branch": branch, "seed": seed, "status": "COMPLETED",
                "mse_std": metrics["mse_std"], "best_val": metrics["best_val"],
                "best_epoch": metrics["best_epoch"],
                "checkpoint_sha256": lock["checkpoint_sha256"]}

    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(devices))) as pool:
        futures = {pool.submit(execute, job, devices[index % len(devices)]): job
                   for index, job in enumerate(jobs)}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda row: (row["branch"], row["seed"]))
    failures = [r for r in results if r["status"] != "COMPLETED"]
    summary = {"status": "PASS_RELU_AUX_PHYSICS_FACTORIAL"
               if not failures else "PARTIAL_FAILURE",
               "jobs": len(results), "results": results, "failures": failures,
               "config_sha256": sha(config_path),
               "base_matrix_sha256": sha(previous_path),
               "test_used_for_selection": False,
               "paper_faithful_result": False,
               "historical_command_proven": False}
    path = out / EXPERIMENT / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
