"""Launch all 54 stronger IEEE rank-4 controls."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path

from rebuttal.build_lrkz_kuramoto_revised_targets_v53 import sha
from rebuttal.run_lrkz_kuramoto_stronger_v55 import ACTIVATIONS, VARIANTS, BUDGET


def launch(root: Path, config_path: Path, output: Path, devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_RANK4_STRONGER_ACTIVE_CONTROLS_V57" or
            config["status"] != "LOCKED_BEFORE_V57_TRAINING_OUTCOMES" or
            config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["training"] != BUDGET or
            not devices or max(Counter(devices).values()) > 2):
        raise ValueError("V57 protocol or device slots changed")
    code_path = root / "rebuttal/run_lrkz_ieee_stronger_v57.py"
    jobs = [(a, v, s) for a in ACTIVATIONS for v in VARIANTS for s in config["seeds"]]
    queue, records = deque(jobs), []
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    started = time.perf_counter()
    while queue or active:
        for slot, device in enumerate(devices):
            if slot in active or not queue:
                continue
            activation, variant, seed = queue.popleft()
            folder = output / activation / variant / str(seed)
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(f"V57 output exists: {folder}")
            label = f"{activation}_{variant}_{seed}"
            log_path = logs / f"{label}.log"
            log = log_path.open("w")
            env = dict(os.environ, PYTHONPATH=f"{root.parent.parent}:{root}",
                       CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            cmd = [sys.executable, "-m", "rebuttal.run_lrkz_ieee_stronger_v57",
                   "--root", str(root), "--config", str(config_path), "--out", str(output),
                   "--activation", activation, "--variant", variant,
                   "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(cmd, cwd=root.parent.parent, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[slot] = (process, label, log, log_path, activation, variant, seed)
            print(f"START {label} GPU {device} SLOT {slot}", flush=True)
        for slot, task in list(active.items()):
            process, label, log, log_path, activation, variant, seed = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            records.append({"activation": activation, "variant": variant, "seed": seed,
                            "status": "PROCESS_PASS" if code == 0 else "PROCESS_FAIL",
                            "exit_code": code, "device": devices[slot], "slot": slot,
                            "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} GPU {devices[slot]} SLOT {slot} exit={code}", flush=True)
        if queue or active:
            time.sleep(2)
    result = {"status": "LRKZ_V57_IEEE_STRONGER_MATRIX_PROCESSES_COMPLETE",
              "expected_jobs": 54, "finished_jobs": len(records),
              "passed_processes": sum(row["exit_code"] == 0 for row in records),
              "failed_processes": sum(row["exit_code"] != 0 for row in records),
              "devices": devices, "wall_sec": time.perf_counter() - started,
              "config_sha256": sha(config_path), "training_code_sha256": sha(code_path),
              "test_used_for_selection": False, "revised_source_numeric_gate_pass": True,
              "original_appendix_j_certified": False, "rows": records}
    output.mkdir(parents=True, exist_ok=True)
    (output / "launch_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["passed_processes"] != 54:
        raise RuntimeError("V57 IEEE matrix failed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    result = launch(args.root.resolve(), args.config.resolve(), args.out.resolve(), args.devices.split(","))
    print(json.dumps({key: result[key] for key in ("status", "expected_jobs", "passed_processes", "failed_processes")}, indent=2))


if __name__ == "__main__":
    main()
