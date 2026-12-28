"""Run the locked 2x2 Q1 legacy-protocol diagnostic without test selection."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:1,cuda:7")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    config = json.loads(config_path.read_text())
    jobs = [(role, int(init_seed)) for role in config["protocols"]
            for init_seed in config["initialization_seeds"]]
    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "jobs": len(jobs),
                          "jobs_detail": jobs, "devices": devices,
                          "output": str(out / "ABOK_Q1_PROTOCOL_FACTORIAL_V1")}, indent=2))
        return
    release = workspace / config["protocols"]["h7_script"]["release"]
    output_root = out / "ABOK_Q1_PROTOCOL_FACTORIAL_V1"
    output_root.mkdir(parents=True, exist_ok=True)

    def execute(job_device):
        role, init_seed, device = job_device
        spec = config["protocols"][role]
        run_root = output_root / role / str(init_seed)
        run_dir = run_root / "results" / "nonlinear_heat_fem" / "ganar_softplus" / "0"
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            return {"role": role, "initialization_seed": init_seed,
                    "status": "REUSED", "metrics": str(metrics_path)}
        code = f"""
import torch
from ganar_lw_independent.run_one import run
torch.manual_seed({init_seed})
run('nonlinear_heat_fem', 'ganar_softplus', 0, epochs=400,
    lambda_rho={spec['lambda_rho']}, lambda_pi={spec['lambda_pi']},
    root={str(release)!r}, device={device!r}, physics_weight=0.0,
            output_root={str(run_root)!r}, gamma_init=-8.0,
    anchor_features=False, ridge_adapter=True)
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = str(release)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        completed = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                                   env=env, capture_output=True, text=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "launcher.log").write_text(completed.stdout + "\n" + completed.stderr)
        if completed.returncode != 0 or not metrics_path.exists():
            return {"role": role, "initialization_seed": init_seed,
                    "status": "FAILED", "returncode": completed.returncode,
                    "log": str(run_dir / "launcher.log")}
        metrics = json.loads(metrics_path.read_text())
        return {"role": role, "initialization_seed": init_seed,
                "status": "COMPLETED", "mse_std": metrics["mse_std"],
                "best_val": metrics["best_val"],
                "best_epoch": metrics["best_epoch"],
                "wall_time": metrics["wall_time"],
                "metrics": str(metrics_path)}

    assignments = [(role, seed, devices[i % len(devices)])
                   for i, (role, seed) in enumerate(jobs)]
    results = []
    with ThreadPoolExecutor(max_workers=min(2, len(assignments))) as pool:
        futures = [pool.submit(execute, assignment) for assignment in assignments]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda row: (row["role"], row["initialization_seed"]))
    summary = {"status": "PASS_Q1_FACTORIAL_DIAGNOSTIC" if all(
                   r["status"] in {"COMPLETED", "REUSED"} for r in results)
               else "PARTIAL_FAILURE",
               "protocol_id": config["protocol_id"], "jobs": len(results),
               "results": results, "test_used_for_selection": False,
               "historical_command_proven": False,
               "claim_boundary": "New Heat legacy-path diagnostic under locked launcher weights and initialization seeds; not a replay of the historical checkpoints and not paper-faithful mechanism evidence."}
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["status"] != "PASS_Q1_FACTORIAL_DIAGNOSTIC":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
