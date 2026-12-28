"""Run the 21 missing random-projector/exact-uniform factorial cells."""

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


def launch(workspace: Path, root: Path, config_path: Path,
           output: Path, devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    gate_path = root / config["source_target_verification"]
    gate = json.loads(gate_path.read_text())
    jobs = deque((system, activation, seed)
                 for system, activations in config["systems"].items()
                 for activation in activations
                 for seed in config["seeds"])
    if (config["protocol_id"] != "LRKZ_H7_RANDOM_PROJECTOR_EXACT_UNIFORM_FACTORIAL_V106" or
            config["variant"] != "random_uniform_exact" or
            config["status"] != "LOCKED_BEFORE_V106_TRAINING_AND_V107_HOLDOUT" or
            gate["status"] != "PASS_LRKZ_V97_EXACT_TRAIN_TRACE_TARGET_REPLAY" or
            not gate["target_reliability_gate_pass"] or
            len(jobs) != 21 or not devices or len(devices) != len(set(devices))):
        raise ValueError("V106 complete factorial gate or job matrix invalid")
    runner = root / "rebuttal/train_lrkz_ru_v106.py"
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active, rows = {}, []
    started = time.perf_counter()
    while jobs or active:
        for slot, gpu in enumerate(devices):
            if slot in active or not jobs:
                continue
            system, activation, seed = jobs.popleft()
            variant = config["variant"]
            label = f"{system}_{activation}_{variant}_{seed}"
            folder = output / system / activation / variant / str(seed)
            metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
            if metric_path.is_file() and checkpoint_path.is_file():
                metric = json.loads(metric_path.read_text())
                hashes = metric["source_hashes"]
                if (metric["status"] == "LRKZ_V106_RANDOM_PROJECTOR_EXACT_UNIFORM_CHECKPOINT" and
                        metric["descriptor_stage_epochs_completed"] ==
                        config["stage_a"]["epochs"] and
                        metric["prediction_stage_epochs_completed"] ==
                        config["stage_b"]["epochs"] and
                        hashes["config"] == sha(config_path) and
                        hashes["training_code"] == sha(runner) and
                        hashes["checkpoint"] == sha(checkpoint_path)):
                    rows.append({"label": label, "exit_code": 0,
                                 "status": "VERIFIED_REUSE"})
                    continue
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(folder)
            log_path = logs / f"{label}.log"
            stream = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.train_lrkz_ru_v106",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT)
            active[slot] = process, label, stream, log_path
            print(f"START {label} GPU {gpu}", flush=True)
        for slot, (process, label, stream, log_path) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            stream.close()
            rows.append({"label": label, "exit_code": code,
                         "status": "PROCESS_PASS" if code == 0 else "PROCESS_FAIL",
                         "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    report = {"status": "LRKZ_V106_21_RANDOM_EXACT_UNIFORM_TRAININGS_COMPLETE",
              "expected_jobs": 21, "finished_jobs": len(rows),
              "passed_jobs": sum(row["exit_code"] == 0 for row in rows),
              "failed_jobs": sum(row["exit_code"] != 0 for row in rows),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path),
                                "target_gate": sha(gate_path),
                                "runner": sha(runner)},
              "rows": rows}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_jobs"] != 21:
        raise RuntimeError("V106 random exact-U matrix incomplete")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    result = launch(args.workspace.resolve(), args.root.resolve(),
                    args.config.resolve(), args.out.resolve(),
                    args.devices.split(","))
    print(json.dumps({"status": result["status"],
                      "passed_jobs": result["passed_jobs"],
                      "failed_jobs": result["failed_jobs"]}, indent=2))


if __name__ == "__main__":
    main()
