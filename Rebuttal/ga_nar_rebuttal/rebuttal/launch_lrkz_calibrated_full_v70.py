"""Launch and account for all 63 prospective V70 model trainings."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    jobs = deque((system, activation, variant, seed)
                 for system, activations in config["systems"].items()
                 for activation in activations
                 for variant in config["variants"]
                 for seed in config["seeds"])
    if len(jobs) != 63 or len(set(devices)) != len(devices):
        raise ValueError("V70 complete matrix or GPU slots changed")
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active, records = {}, []
    started = time.perf_counter()
    runner = root / "rebuttal/run_lrkz_calibrated_full_v70.py"
    while jobs or active:
        for slot, gpu in enumerate(devices):
            if slot in active or not jobs:
                continue
            system, activation, variant, seed = jobs.popleft()
            label = f"{system}_{activation}_{variant}_{seed}"
            folder = output / system / activation / variant / str(seed)
            if (folder / "metrics.json").is_file() and (folder / "checkpoint.pt").is_file():
                metric = json.loads((folder / "metrics.json").read_text())
                if (metric["status"] == "LRKZ_V70_FROZEN_VALIDATION_SELECTED_CHECKPOINT" and
                        metric["epochs_completed"] == 400 and
                        metric["source_hashes"]["config"] == sha(config_path) and
                        metric["source_hashes"]["runner"] == sha(runner) and
                        metric["source_hashes"]["checkpoint"] == sha(folder / "checkpoint.pt")):
                    records.append({"label": label, "exit_code": 0, "status": "VERIFIED_REUSE"})
                    continue
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(folder)
            log_path = logs / f"{label}.log"
            stream = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_calibrated_full_v70",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT)
            active[slot] = (process, label, stream, log_path)
            print(f"START {label} GPU {gpu}", flush=True)
        for slot, (process, label, stream, log_path) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            stream.close()
            records.append({"label": label, "exit_code": code,
                            "status": "PROCESS_PASS" if code == 0 else "PROCESS_FAIL",
                            "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    report = {"status": "LRKZ_V70_ALL_TRAININGS_COMPLETE",
              "expected_jobs": 63, "completed_jobs": len(records),
              "passed_jobs": sum(row["exit_code"] == 0 for row in records),
              "failed_jobs": sum(row["exit_code"] != 0 for row in records),
              "wall_sec": time.perf_counter() - started,
              "config_sha256": sha(config_path), "runner_sha256": sha(runner),
              "rows": records}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_jobs"] != 63:
        raise RuntimeError("V70 matrix incomplete; inspect per-job logs")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    report = launch(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                    args.out.resolve(), args.devices.split(","))
    print(json.dumps({key: report[key] for key in
                      ("status", "passed_jobs", "failed_jobs")}, indent=2))


if __name__ == "__main__":
    main()
