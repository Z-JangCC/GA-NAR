"""Fill an otherwise idle GPU with disjoint V70 Heat jobs."""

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
           gpu: str, parallel: int) -> dict:
    config = json.loads(config_path.read_text())
    jobs = deque((activation, variant, seed)
                 for activation in config["systems"]["nonlinear_heat_fem"]
                 for variant in config["variants"]
                 for seed in config["seeds"])
    if len(jobs) != 18 or not 1 <= parallel <= 4:
        raise ValueError("V70 Heat auxiliary matrix changed")
    logs = output / "logs/aux_heat"
    logs.mkdir(parents=True, exist_ok=True)
    active, rows = {}, []
    started = time.perf_counter()
    while jobs or active:
        for slot in range(parallel):
            if slot in active or not jobs:
                continue
            activation, variant, seed = jobs.popleft()
            label = f"nonlinear_heat_fem_{activation}_{variant}_{seed}"
            folder = output / "nonlinear_heat_fem" / activation / variant / str(seed)
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(f"V70 Heat job already running or incomplete: {folder}")
            log_path = logs / f"{label}.log"
            stream = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_calibrated_full_v70",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", "nonlinear_heat_fem", "--activation", activation,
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
            rows.append({"label": label, "exit_code": code, "log": str(log_path)})
            del active[slot]
            print(f"DONE AUX {label} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    report = {"status": "LRKZ_V70_AUX_HEAT_COMPLETE",
              "expected_jobs": 18, "passed_jobs": sum(row["exit_code"] == 0 for row in rows),
              "failed_jobs": sum(row["exit_code"] != 0 for row in rows),
              "gpu": gpu, "parallel": parallel,
              "wall_sec": time.perf_counter() - started,
              "config_sha256": sha(config_path), "rows": rows}
    (output / "aux_heat_launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_jobs"] != 18:
        raise RuntimeError("V70 auxiliary Heat matrix failed")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    report = launch(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                    args.out.resolve(), args.gpu, args.parallel)
    print(json.dumps({key: report[key] for key in
                      ("status", "passed_jobs", "failed_jobs")}, indent=2))


if __name__ == "__main__":
    main()
