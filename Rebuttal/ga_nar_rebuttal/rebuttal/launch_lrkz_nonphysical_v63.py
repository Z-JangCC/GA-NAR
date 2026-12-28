"""Launch all 42 additional nonphysical active-GANR controls."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path

from rebuttal.run_lrkz_nonphysical_v63 import sha


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_ADDITIONAL_NO_PHYSICS_CONTROLS_V63" or
            config["status"] != "LOCKED_BEFORE_V63_MODEL_AND_V64_HOLDOUT_OUTCOMES" or
            config["seeds"] != [0, 1, 2] or
            config["variants"] != ["random_input_conditioning", "random_uniform_no_physics"] or
            not devices or max(Counter(devices).values()) > 2):
        raise ValueError("V63 matrix or device slots changed")
    jobs = [(system, activation, variant, seed)
            for system, activations in config["systems"].items()
            for activation in activations
            for variant in config["variants"] for seed in config["seeds"]]
    if len(jobs) != 42:
        raise ValueError("V63 matrix incomplete")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V63 output exists: {output}")
    logs = output / "logs"
    logs.mkdir(parents=True)
    queue, active, rows = deque(jobs), {}, []
    started = time.perf_counter()
    while queue or active:
        for slot, device in enumerate(devices):
            if slot in active or not queue:
                continue
            system, activation, variant, seed = queue.popleft()
            label = f"{system}_{activation}_{variant}_{seed}"
            log_path = logs / f"{label}.log"
            log = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_nonphysical_v63",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[slot] = (process, label, log, log_path, system, activation, variant, seed)
            print(f"START {label} GPU {device} SLOT {slot}", flush=True)
        for slot, task in list(active.items()):
            process, label, log, log_path, system, activation, variant, seed = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            rows.append({"system": system, "activation": activation,
                         "variant": variant, "seed": seed,
                         "exit_code": code, "device": devices[slot],
                         "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} exit={code}", flush=True)
        if queue or active:
            time.sleep(2)
    result = {
        "status": "LRKZ_V63_NO_PHYSICS_MATRIX_PROCESSES_COMPLETE",
        "expected_jobs": 42, "finished_jobs": len(rows),
        "passed_processes": sum(row["exit_code"] == 0 for row in rows),
        "failed_processes": sum(row["exit_code"] != 0 for row in rows),
        "wall_sec": time.perf_counter() - started,
        "config_sha256": sha(config_path),
        "training_code_sha256": sha(root / "rebuttal/run_lrkz_nonphysical_v63.py"),
        "test_used_for_selection": False,
        "reviewer_specified_control": False,
        "rows": rows,
    }
    (output / "launch_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["passed_processes"] != 42:
        raise RuntimeError("V63 model training failures; inspect logs")
    return result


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
                      ("status", "expected_jobs", "passed_processes", "failed_processes")},
                     indent=2))


if __name__ == "__main__":
    main()
