"""Schedule the exploratory E03 representative matrix across CUDA devices."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time


JOBS = [(system, activation, variant, seed)
        for system, activation in (("ieee118_acpf", "relu"),
                                   ("kuramoto64", "relu"),
                                   ("nonlinear_heat_fem", "softplus"))
        for variant in ("physics_true", "projector_random", "allocation_uniform")
        for seed in (0, 1, 2)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    workspace, out = args.workspace.resolve(), args.out.resolve()
    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    if not devices:
        raise ValueError("at least one CUDA device is required")
    launcher = workspace / "Rebuttal/ga_nar_rebuttal/rebuttal/run_exploratory_e03.py"
    log_root = out / "E03_EXPLORATORY_REPRESENTATIVE/logs"
    log_root.mkdir(parents=True, exist_ok=True)
    queue = deque(JOBS)
    active = {}
    records = []
    started = time.time()
    base_env = os.environ.copy()
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"
    base_env["OMP_NUM_THREADS"] = "1"
    base_env["OPENBLAS_NUM_THREADS"] = "1"
    base_env["MKL_NUM_THREADS"] = "1"
    base_env["PYTHONPATH"] = ".:Rebuttal/ga_nar_rebuttal"
    while queue or active:
        for device in devices:
            if device in active or not queue:
                continue
            system, activation, variant, seed = queue.popleft()
            label = f"{system}__{variant}__seed{seed}"
            log_path = log_root / f"{label}.log"
            log = log_path.open("w")
            env = dict(base_env)
            env["CUDA_VISIBLE_DEVICES"] = device
            command = [sys.executable, "-m", "rebuttal.run_exploratory_e03",
                       "--workspace", str(workspace), "--out", str(out),
                       "--device", "cuda:0", "--epochs", str(args.epochs),
                       "--batch-size", str(args.batch_size),
                       "--single-system", system, "--single-activation", activation,
                       "--single-variant", variant, "--single-seed", str(seed)]
            process = subprocess.Popen(command, cwd=workspace, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[device] = (process, label, log, time.time())
            print(f"START device={device} {label}", flush=True)
        finished = []
        for device, (process, label, log, launch_time) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            finished.append(device)
            records.append({"label": label, "device": device, "returncode": code,
                            "wall_sec": time.time() - launch_time,
                            "log": str(log.name),
                            "status": "PASS_PROCESS" if code == 0 else "FAIL_PROCESS"})
            print(f"DONE device={device} {label} returncode={code}", flush=True)
        for device in finished:
            del active[device]
        if queue or active:
            time.sleep(2)
    summary = {"status": "E03_EXPLORATORY_MULTIGPU_MATRIX_FINISHED",
               "experiment_id": "E03_EXPLORATORY_REPRESENTATIVE",
               "jobs_expected": len(JOBS), "jobs_finished": len(records),
               "jobs_passed_process": sum(row["returncode"] == 0 for row in records),
               "jobs_failed_process": sum(row["returncode"] != 0 for row in records),
               "devices": devices, "epochs_requested": args.epochs,
               "batch_size": args.batch_size,
               "gate_status": "EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM",
               "scientific_performance_result": False,
               "test_used_for_selection": False,
               "wall_sec": time.time() - started, "jobs": records}
    summary_path = out / "E03_EXPLORATORY_REPRESENTATIVE/multigpu_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in (
        "status", "jobs_expected", "jobs_finished", "jobs_passed_process",
        "jobs_failed_process", "gate_status")}, indent=2), flush=True)
    if summary["jobs_failed_process"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
