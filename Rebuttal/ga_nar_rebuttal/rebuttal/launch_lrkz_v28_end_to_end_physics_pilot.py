"""Run all twelve V28 physics-only development jobs without test evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reusable(folder: Path, config: Path, script: Path) -> bool:
    metrics, checkpoint = folder / "metrics.json", folder / "checkpoint.pt"
    if not metrics.is_file() or not checkpoint.is_file():
        return False
    saved = json.loads(metrics.read_text())
    return (saved["status"] == "LRKZ_V28_END_TO_END_PHYSICS_PILOT_TRAIN_VALIDATION_ONLY" and
            saved["source_hashes"]["config"] == sha(config) and
            saved["source_hashes"]["training_code"] == sha(script) and
            saved["source_hashes"]["checkpoint"] == sha(checkpoint) and
            not saved["test_used_for_selection_or_training"])


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    if config["protocol_id"] != "LRKZ_V28_EXPANDED_GEOMETRY_END_TO_END_PHYSICS_PILOT" or not devices:
        raise ValueError("V28 launch protocol or devices invalid")
    script = root / "rebuttal/run_lrkz_v28_end_to_end_physics_pilot.py"
    jobs = [(system, activation, seed) for system, activations in config["systems"].items()
            for activation in activations for seed in config["seeds"]]
    if len(jobs) != 12:
        raise ValueError("V28 job matrix is incomplete")
    queue = deque()
    records = []
    for system, activation, seed in jobs:
        folder = output / system / activation / str(seed)
        if reusable(folder, config_path, script):
            records.append({"system": system, "activation": activation,
                            "seed": seed, "exit_code": 0, "status": "VERIFIED_REUSE"})
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"V28 incomplete job exists: {folder}")
        else:
            queue.append((system, activation, seed))
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    started = time.perf_counter()
    while queue or active:
        for device in devices:
            if device in active or not queue:
                continue
            system, activation, seed = queue.popleft()
            label = f"{system}_{activation}_{seed}"
            log_path = logs / f"{label}.log"
            log = log_path.open("w")
            env = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       CUDA_VISIBLE_DEVICES=device, OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_v28_end_to_end_physics_pilot",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[device] = (process, log, log_path, system, activation, seed)
            print(f"START V28 {label} GPU {device}", flush=True)
        for device, task in list(active.items()):
            process, log, log_path, system, activation, seed = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            records.append({"system": system, "activation": activation,
                            "seed": seed, "exit_code": code,
                            "status": "PASS" if code == 0 else "FAIL",
                            "log": str(log_path)})
            del active[device]
            print(f"DONE V28 {system}/{activation}/{seed} exit={code}", flush=True)
        if queue or active:
            time.sleep(2)
    report = {"status": "LRKZ_V28_PHYSICS_ONLY_DEVELOPMENT_MATRIX_COMPLETE",
              "jobs_expected": 12, "jobs_finished": len(records),
              "jobs_passed": sum(row["exit_code"] == 0 for row in records),
              "jobs_failed": sum(row["exit_code"] != 0 for row in records),
              "config_sha256": sha(config_path), "training_code_sha256": sha(script),
              "wall_sec": time.perf_counter() - started,
              "test_evaluation_started": False,
              "causal_attribution_claim_allowed": False,
              "jobs": records}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["jobs_passed"] != 12:
        raise RuntimeError("V28 development matrix has failed jobs")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    result = launch(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                    args.out.resolve(), args.devices.split(","))
    print(json.dumps({key: result[key] for key in
                      ("status", "jobs_expected", "jobs_finished", "jobs_passed", "jobs_failed")}, indent=2))


if __name__ == "__main__":
    main()
