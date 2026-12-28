"""Run disjoint final-system V84 jobs before the main queue reaches them."""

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


SYSTEMS = ("elastic_membrane_5x5", "poisson_boltzmann_6x6")


def launch(workspace: Path, root: Path, config_path: Path,
           output: Path, devices: list[str], systems=SYSTEMS,
           report_name: str = "aux_launch_summary.json") -> dict:
    config = json.loads(config_path.read_text())
    jobs = deque((system, activation, variant, seed)
                 for system in systems
                 for activation in config["missing_extension_settings"][system]
                 for variant in config["variants"]
                 for seed in config["seeds"])
    if len(jobs) != 36 or len(set(devices)) != len(devices):
        raise ValueError("V84 auxiliary matrix or devices invalid")
    runner = root / "rebuttal/train_lrkz_relu_swiglu_v84.py"
    logs = output / "logs/aux"
    logs.mkdir(parents=True, exist_ok=True)
    active, rows = {}, []
    started = time.perf_counter()
    while jobs or active:
        for slot, gpu in enumerate(devices):
            if slot in active or not jobs:
                continue
            system, activation, variant, seed = jobs.popleft()
            label = f"{system}_{activation}_{variant}_{seed}"
            folder = output / system / activation / variant / str(seed)
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(f"V84 aux job collision: {folder}")
            log_path = logs / f"{label}.log"
            stream = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.train_lrkz_relu_swiglu_v84",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT)
            active[slot] = (process, label, stream, log_path)
            print(f"START AUX {label} GPU {gpu}", flush=True)
        for slot, (process, label, stream, log_path) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            stream.close()
            rows.append({"label": label, "exit_code": code,
                         "log": str(log_path)})
            del active[slot]
            print(f"DONE AUX {label} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    report = {"status": "LRKZ_V84_AUX_FINAL_SYSTEMS_COMPLETE",
              "expected_jobs": 36,
              "passed_jobs": sum(row["exit_code"] == 0 for row in rows),
              "failed_jobs": sum(row["exit_code"] != 0 for row in rows),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path),
                                "runner": sha(runner)},
              "rows": rows}
    (output / report_name).write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_jobs"] != 36:
        raise RuntimeError("V84 auxiliary jobs incomplete")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--report-name", default="aux_launch_summary.json")
    args = parser.parse_args()
    report = launch(args.workspace.resolve(), args.root.resolve(),
                    args.config.resolve(), args.out.resolve(), args.devices.split(","),
                    tuple(args.systems.split(",")), args.report_name)
    print(json.dumps({"status": report["status"],
                      "passed_jobs": report["passed_jobs"]}, indent=2))


if __name__ == "__main__":
    main()
