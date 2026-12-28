"""Run the complete nine-job V69 calibrated development matrix."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    jobs = deque((system, activation, variant, seed)
                 for system, activations in config["systems"].items()
                 for activation in activations
                 for variant in config["variants"]
                 for seed in config["seeds"])
    if len(jobs) != 9 or len(set(devices)) != len(devices):
        raise ValueError("V69 training matrix or devices changed")
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active, records = {}, []
    started = time.perf_counter()
    while jobs or active:
        for slot, gpu in enumerate(devices):
            if slot in active or not jobs:
                continue
            system, activation, variant, seed = jobs.popleft()
            label = f"{system}_{activation}_{variant}_{seed}"
            folder = output / system / activation / variant / str(seed)
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(folder)
            log_path = logs / f"{label}.log"
            stream = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_calibrated_pilot_v69",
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
            records.append({"label": label, "exit_code": code, "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    report = {"status": "LRKZ_V69_DEVELOPMENT_LAUNCH_COMPLETE",
              "expected_jobs": 9, "passed_jobs": sum(r["exit_code"] == 0 for r in records),
              "failed_jobs": sum(r["exit_code"] != 0 for r in records),
              "wall_sec": time.perf_counter() - started, "rows": records}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["failed_jobs"]:
        raise RuntimeError("V69 training failed; inspect logs")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    report = launch(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                    args.out.resolve(), args.devices.split(","))
    print(json.dumps({k: report[k] for k in ("status", "passed_jobs", "failed_jobs")}, indent=2))


if __name__ == "__main__":
    main()
