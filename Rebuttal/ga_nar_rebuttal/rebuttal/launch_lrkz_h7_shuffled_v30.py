"""Run all 21 seven-setting jointly shuffled rho/pi control jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reusable(folder: Path, config: Path, training_code: Path) -> bool:
    metrics, checkpoint, vectors = (folder / name for name in
                                    ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
    if not all(path.is_file() for path in (metrics, checkpoint, vectors)):
        return False
    try:
        record = json.loads(metrics.read_text())
        hashes = record["source_hashes"]
        return (record["status"] == "V30_REVISED_ACTIVE_GANR_SHUFFLED_TARGETS_EXPLORATORY_GATE_UNCERTIFIED" and
                record["protocol_id"] == "LRKZ_H7_JOINTLY_SHUFFLED_TARGETS_V30" and
                hashes["protocol"] == sha(config) and
                hashes["training_code"] == sha(training_code) and
                hashes["checkpoint"] == sha(checkpoint) and
                hashes["vectors"] == sha(vectors))
    except (OSError, KeyError, ValueError):
        return False


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    if config["protocol_id"] != "LRKZ_H7_JOINTLY_SHUFFLED_TARGETS_V30" or not devices:
        raise ValueError("unexpected V30 protocol or no devices")
    training_code = root / "rebuttal/run_lrkz_h7_shuffled_v30.py"
    jobs = [(system, activation, variant, seed)
            for system, activations in config["systems"].items()
            for activation in activations
            for variant in config["variants"]
            for seed in config["seeds"]]
    if len(jobs) != 21:
        raise ValueError("V30 matrix is not the full 7x1x3 product")
    queue = deque()
    records = []
    for system, activation, variant, seed in jobs:
        folder = output / system / activation / variant / str(seed)
        if reusable(folder, config_path, training_code):
            records.append({"system": system, "activation": activation, "variant": variant,
                            "seed": seed, "status": "VERIFIED_REUSE", "exit_code": 0})
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"incomplete V30 run exists; inspect before launch: {folder}")
        else:
            queue.append((system, activation, variant, seed))
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    started = time.perf_counter()
    while queue or active:
        for device in devices:
            if device in active or not queue:
                continue
            system, activation, variant, seed = queue.popleft()
            label = f"{system}_{activation}_{variant}_{seed}"
            log_path = logs / f"{label}.log"
            log = log_path.open("w")
            env = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_h7_shuffled_v30",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[device] = (process, label, log, log_path, system, activation, variant, seed)
            print(f"START {label} GPU {device}", flush=True)
        for device, task in list(active.items()):
            process, label, log, log_path, system, activation, variant, seed = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            records.append({"system": system, "activation": activation, "variant": variant,
                            "seed": seed, "status": "PROCESS_PASS" if code == 0 else "PROCESS_FAIL",
                            "exit_code": code, "device": device, "log": str(log_path)})
            del active[device]
            print(f"DONE {label} GPU {device} exit={code}", flush=True)
        if queue or active:
            time.sleep(2)
    report = {"status": "LRKZ_H7_V30_SHUFFLED_MATRIX_PROCESSES_COMPLETE",
              "expected_jobs": 21, "finished_jobs": len(records),
              "passed_processes": sum(row["exit_code"] == 0 for row in records),
              "failed_processes": sum(row["exit_code"] != 0 for row in records),
              "devices": devices, "wall_sec": time.perf_counter() - started,
              "config_sha256": sha(config_path), "training_code_sha256": sha(training_code),
              "test_used_for_selection": False, "appendix_j_certified": False,
              "rows": records}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_processes"] != 21:
        raise RuntimeError("V30 matrix contains failed processes; inspect logs")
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
