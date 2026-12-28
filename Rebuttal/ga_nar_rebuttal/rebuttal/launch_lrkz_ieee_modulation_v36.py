"""Launch all 54 IEEE matched arms at the preregistered modulation scale."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path

from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reusable(folder: Path, root: Path, config: Path, training_code: Path) -> bool:
    metrics, checkpoint = folder / "metrics.json", folder / "checkpoint.pt"
    if not metrics.is_file() or not checkpoint.is_file():
        return False
    try:
        row = json.loads(metrics.read_text())
        sources = row["source_hashes"]
        return (
            row["status"] == "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY"
            and row["protocol_id"] == "LRKZ_IEEE_REVISED_GATE_MODULATION_SCALE_V36"
            and not row["test_used_for_selection_or_training"]
            and not row["test_evaluation_started"]
            and row["revised_source_gate_pass"]
            and sources["protocol"] == sha(config)
            and sources["training_code"] == sha(training_code)
            and sources["model_code"] == sha(root / "rebuttal/model.py")
            and sources["checkpoint"] == sha(checkpoint)
        )
    except (OSError, KeyError, ValueError, TypeError):
        return False


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_REVISED_GATE_MODULATION_SCALE_V36" or
            config["status"] != "LOCKED_BEFORE_V36_TRAINING" or
            config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["training"] != BUDGET or
            not devices or max(Counter(devices).values()) > 2):
        raise ValueError("V36 task matrix or device slots changed")
    training_code = root / "rebuttal/run_lrkz_ieee_modulation_v36.py"
    jobs = [(activation, variant, seed)
            for activation in ACTIVATIONS for variant in VARIANTS for seed in config["seeds"]]
    if len(jobs) != 54:
        raise ValueError("V36 matrix is not complete")
    queue = deque()
    records = []
    for activation, variant, seed in jobs:
        folder = output / activation / variant / str(seed)
        if reusable(folder, root, config_path, training_code):
            records.append({"activation": activation, "variant": variant,
                            "seed": seed, "status": "VERIFIED_REUSE", "exit_code": 0})
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"incomplete V36 run exists: {folder}")
        else:
            queue.append((activation, variant, seed))
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    started = time.perf_counter()
    while queue or active:
        for slot, device in enumerate(devices):
            if slot in active or not queue:
                continue
            activation, variant, seed = queue.popleft()
            label = f"{activation}_{variant}_{seed}"
            log_path = logs / f"{label}.log"
            log = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_ieee_modulation_v36",
                       "--root", str(root), "--config", str(config_path),
                       "--out", str(output), "--activation", activation,
                       "--variant", variant, "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[slot] = (process, label, log, log_path, activation, variant, seed)
            print(f"START {label} GPU {device} SLOT {slot}", flush=True)
        for slot, task in list(active.items()):
            process, label, log, log_path, activation, variant, seed = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            records.append({"activation": activation, "variant": variant,
                            "seed": seed, "status": "PROCESS_PASS" if code == 0 else "PROCESS_FAIL",
                            "exit_code": code, "device": devices[slot], "slot": slot,
                            "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} GPU {devices[slot]} SLOT {slot} exit={code}", flush=True)
        if queue or active:
            time.sleep(2)
    report = {
        "status": "LRKZ_V36_IEEE_MODULATION_MATRIX_PROCESSES_COMPLETE",
        "expected_jobs": 54, "finished_jobs": len(records),
        "passed_processes": sum(row["exit_code"] == 0 for row in records),
        "failed_processes": sum(row["exit_code"] != 0 for row in records),
        "devices": devices, "wall_sec": time.perf_counter() - started,
        "config_sha256": sha(config_path), "training_code_sha256": sha(training_code),
        "test_used_for_selection": False,
        "original_appendix_j_certified": False,
        "rows": records,
    }
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_processes"] != 54:
        raise RuntimeError("V36 contains failed jobs; inspect logs")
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
                      ("status", "expected_jobs", "finished_jobs", "passed_processes",
                       "failed_processes", "wall_sec")}, indent=2))


if __name__ == "__main__":
    main()
