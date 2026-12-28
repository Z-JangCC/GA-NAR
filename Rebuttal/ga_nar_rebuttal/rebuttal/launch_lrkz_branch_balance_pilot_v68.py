"""Launch the complete matched V68 development matrix on idle GPUs."""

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
    jobs = deque((system, activation, variant, candidate, seed)
                 for system, activations in config["systems"].items()
                 for activation in activations
                 for variant in config["variants"]
                 for candidate in config["candidates"]
                 for seed in config["seeds"])
    expected = len(jobs)
    if expected != 18 or len(devices) != len(set(devices)):
        raise ValueError("V68 matrix or GPU allocation changed")
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active, results = {}, []
    started = time.perf_counter()
    while jobs or active:
        for slot, gpu in enumerate(devices):
            if slot in active or not jobs:
                continue
            system, activation, variant, candidate, seed = jobs.popleft()
            label = f"{system}_{activation}_{variant}_{candidate}_{seed}"
            folder = output / system / activation / variant / candidate / str(seed)
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(folder)
            log_path = logs / f"{label}.log"
            stream = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_branch_balance_pilot_v68",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--candidate", candidate,
                       "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT)
            active[slot] = (process, label, stream, log_path)
            print(f"START {label} GPU {gpu}", flush=True)
        for slot, (process, label, stream, log_path) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            stream.close()
            results.append({"label": label, "exit_code": code, "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    report = {"status": "LRKZ_V68_PILOT_LAUNCH_COMPLETE",
              "expected_jobs": expected, "passed_jobs": sum(r["exit_code"] == 0 for r in results),
              "failed_jobs": sum(r["exit_code"] != 0 for r in results),
              "wall_sec": time.perf_counter() - started, "rows": results}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["failed_jobs"]:
        raise RuntimeError("V68 pilot failed; inspect per-job logs")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    result = launch(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                    args.out.resolve(), args.devices.split(","))
    print(json.dumps({key: result[key] for key in
                      ("status", "passed_jobs", "failed_jobs")}, indent=2))


if __name__ == "__main__":
    main()
