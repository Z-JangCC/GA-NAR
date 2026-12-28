"""Launch the complete 18-setting active-GANR attribution matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from collections import Counter
from pathlib import Path

from rebuttal.run_lrkz_full18_v32 import SYSTEMS, VARIANTS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reusable(folder: Path, root: Path, config: Path, training_code: Path) -> bool:
    metrics = folder / "metrics.json"
    checkpoint = folder / "checkpoint.pt"
    if not metrics.is_file() or not checkpoint.is_file():
        return False
    try:
        row = json.loads(metrics.read_text())
        sources = row["source_hashes"]
        return (
            row["status"] == "V32_ACTIVE_GANR_FULL18_VALIDATION_ONLY_GATE_UNCERTIFIED"
            and row["protocol_id"] == "LRKZ_FULL18_ACTIVE_GEOMETRY_V32"
            and not row["test_used_for_selection_or_training"]
            and not row["test_evaluation_started"]
            and sources["protocol"] == sha(config)
            and sources["training_code"] == sha(training_code)
            and sources["asset_loader_code"] == sha(root / "rebuttal/run_lrkz_h7_revised_v23.py")
            and sources["model_code"] == sha(root / "rebuttal/model.py")
            and sources["checkpoint"] == sha(checkpoint)
        )
    except (OSError, KeyError, ValueError, TypeError):
        return False


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_FULL18_ACTIVE_GEOMETRY_V32" or
            config["status"] != "LOCKED_BEFORE_V32_TRAINING" or
            config["systems"] != SYSTEMS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["training"] != BUDGET or
            not devices or max(Counter(devices).values()) > 2):
        raise ValueError("unexpected V32 matrix or devices")
    training_code = root / "rebuttal/run_lrkz_full18_v32.py"
    jobs = [(system, activation, variant, seed)
            for system, activations in SYSTEMS.items()
            for activation in activations
            for variant in VARIANTS
            for seed in config["seeds"]]
    if len(jobs) != 162:
        raise ValueError("V32 matrix is not the full 18x3x3 product")
    queue = deque()
    records = []
    for system, activation, variant, seed in jobs:
        folder = output / system / activation / variant / str(seed)
        if reusable(folder, root, config_path, training_code):
            records.append({"system": system, "activation": activation,
                            "variant": variant, "seed": seed,
                            "status": "VERIFIED_REUSE", "exit_code": 0})
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"incomplete V32 run exists; inspect: {folder}")
        else:
            queue.append((system, activation, variant, seed))
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    started = time.perf_counter()
    while queue or active:
        for slot, device in enumerate(devices):
            if slot in active or not queue:
                continue
            system, activation, variant, seed = queue.popleft()
            label = f"{system}_{activation}_{variant}_{seed}"
            log_path = logs / f"{label}.log"
            log = log_path.open("w")
            env = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_full18_v32",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[slot] = (process, label, log, log_path, system, activation, variant, seed)
            print(f"START {label} GPU {device} SLOT {slot}", flush=True)
        for slot, task in list(active.items()):
            process, label, log, log_path, system, activation, variant, seed = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            records.append({"system": system, "activation": activation,
                            "variant": variant, "seed": seed,
                            "status": "PROCESS_PASS" if code == 0 else "PROCESS_FAIL",
                            "exit_code": code, "device": devices[slot], "slot": slot,
                            "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} GPU {devices[slot]} SLOT {slot} exit={code}", flush=True)
        if queue or active:
            time.sleep(2)
    report = {
        "status": "LRKZ_FULL18_V32_MATRIX_PROCESSES_COMPLETE",
        "expected_jobs": 162, "finished_jobs": len(records),
        "passed_processes": sum(row["exit_code"] == 0 for row in records),
        "failed_processes": sum(row["exit_code"] != 0 for row in records),
        "devices": devices, "wall_sec": time.perf_counter() - started,
        "config_sha256": sha(config_path), "training_code_sha256": sha(training_code),
        "test_used_for_selection": False, "appendix_j_certified": False,
        "rows": records,
    }
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_processes"] != 162:
        raise RuntimeError("V32 matrix contains failed processes; inspect logs")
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
