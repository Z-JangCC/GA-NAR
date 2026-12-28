"""Launch all 18 train-only distribution-matched random IEEE controls."""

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

from rebuttal.run_lrkz_ieee_quantile_v40 import ACTIVATIONS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reusable(folder: Path, root: Path, config: Path, code: Path) -> bool:
    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
    if not metric_path.is_file() or not checkpoint_path.is_file():
        return False
    try:
        metric = json.loads(metric_path.read_text())
        hashes = metric["source_hashes"]
        return (metric["status"] == "LRKZ_V40_RANDOM_QUANTILE_MATCHED_ACTIVE_VALIDATION_ONLY" and
                metric["protocol_id"] == "LRKZ_IEEE_QUANTILE_MATCHED_RANDOM_CONTROL_V40" and
                not metric["test_used_for_training_or_selection"] and
                not metric["test_evaluation_started"] and
                hashes["config"] == sha(config) and
                hashes["training_code"] == sha(code) and
                hashes["model_code"] == sha(root / "rebuttal/model.py") and
                hashes["checkpoint"] == sha(checkpoint_path))
    except (OSError, KeyError, TypeError, ValueError):
        return False


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_QUANTILE_MATCHED_RANDOM_CONTROL_V40" or
            config["status"] != "LOCKED_BEFORE_V40_TARGET_CONSTRUCTION" or
            config["activations"] != ACTIVATIONS or config["seeds"] != [0, 1, 2] or
            config["training"] != BUDGET or not devices or
            max(Counter(devices).values()) > 2):
        raise ValueError("V40 complete task matrix or device slots changed")
    code_path = root / "rebuttal/run_lrkz_ieee_quantile_v40.py"
    jobs = [(activation, seed) for activation in ACTIVATIONS for seed in config["seeds"]]
    if len(jobs) != 18:
        raise ValueError("V40 needs all 18 activation/seed jobs")
    queue = deque()
    records = []
    for activation, seed in jobs:
        folder = output / activation / str(seed)
        if reusable(folder, root, config_path, code_path):
            records.append({"activation": activation, "seed": seed,
                            "status": "VERIFIED_REUSE", "exit_code": 0})
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"incomplete V40 job exists: {folder}")
        else:
            queue.append((activation, seed))
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    started = time.perf_counter()
    while queue or active:
        for slot, device in enumerate(devices):
            if slot in active or not queue:
                continue
            activation, seed = queue.popleft()
            label = f"{activation}_{seed}"
            log_path = logs / f"{label}.log"
            log = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_ieee_quantile_v40",
                       "--root", str(root), "--config", str(config_path),
                       "--out", str(output), "--activation", activation,
                       "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[slot] = (process, label, log, log_path, activation, seed)
            print(f"START {label} GPU {device} SLOT {slot}", flush=True)
        for slot, task in list(active.items()):
            process, label, log, log_path, activation, seed = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            records.append({"activation": activation, "seed": seed,
                            "status": "PROCESS_PASS" if code == 0 else "PROCESS_FAIL",
                            "exit_code": code, "device": devices[slot], "slot": slot,
                            "log": str(log_path)})
            del active[slot]
            print(f"DONE {label} GPU {devices[slot]} SLOT {slot} exit={code}", flush=True)
        if queue or active:
            time.sleep(2)
    report = {"status": "LRKZ_V40_18_DISTRIBUTION_MATCHED_RANDOM_PROCESSES_COMPLETE",
              "expected_jobs": 18, "finished_jobs": len(records),
              "passed_processes": sum(row["exit_code"] == 0 for row in records),
              "failed_processes": sum(row["exit_code"] != 0 for row in records),
              "devices": devices, "wall_sec": time.perf_counter() - started,
              "config_sha256": sha(config_path), "training_code_sha256": sha(code_path),
              "test_used_for_selection": False,
              "original_appendix_j_certified": False,
              "rows": records}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_processes"] != 18:
        raise RuntimeError("V40 has failed jobs; inspect logs")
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
                      ("status", "expected_jobs", "passed_processes", "failed_processes")}, indent=2))


if __name__ == "__main__":
    main()
