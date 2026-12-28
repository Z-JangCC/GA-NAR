"""Run the equal-budget V65 candidate search and confirmation seeds."""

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


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reusable(folder: Path, root: Path, config_path: Path, code_path: Path) -> bool:
    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
    if not metric_path.is_file() or not checkpoint_path.is_file():
        return False
    try:
        metric = json.loads(metric_path.read_text())
        source = metric["source_hashes"]
        return (metric["status"] == "LRKZ_V65_EQUAL_SEARCH_VALIDATION_ONLY_CHECKPOINT" and
                metric["epochs_completed"] == 400 and
                not metric["test_or_holdout_used_for_training_or_selection"] and
                source["config"] == sha(config_path) and
                source["training_code"] == sha(code_path) and
                source["model_code"] == sha(root / "rebuttal/model.py") and
                source["checkpoint"] == sha(checkpoint_path))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def launch(workspace: Path, root: Path, config_path: Path, output: Path,
           devices: list[str], stage: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_FIVE_ARM_EQUAL_VALIDATION_SEARCH_V65" or
            config["status"] != "LOCKED_BEFORE_V65_TRAINING_AND_V66_HOLDOUT_OUTCOMES" or
            config["candidate_grid"].keys() != {"A", "B"} or
            config["seeds"] != [0, 1, 2] or
            stage not in ("pilot", "final") or not devices or
            max(Counter(devices).values()) > 2):
        raise ValueError("V65 search matrix or device slots changed")
    code_path = root / "rebuttal/run_lrkz_equal_search_v65.py"
    selection_path = output / "selection_summary.json"
    selection = None
    if stage == "final":
        selection = json.loads(selection_path.read_text())
        if (selection["status"] != "LRKZ_V65_VALIDATION_ONLY_CANDIDATES_SELECTED" or
                selection["source_hashes"]["config"] != sha(config_path) or
                selection["test_or_holdout_used_for_selection"]):
            raise ValueError("V65 final stage requires frozen validation selection")
    jobs = []
    for system, activations in config["systems"].items():
        for activation in activations:
            for variant in config["variants"]:
                if stage == "pilot":
                    jobs.extend((system, activation, variant, candidate, 0)
                                for candidate in ("A", "B"))
                else:
                    candidate = selection["selected_candidates"][f"{system}/{activation}/{variant}"]
                    jobs.extend((system, activation, variant, candidate, seed)
                                for seed in config["final_confirmation_seeds"])
    if len(jobs) != 70:
        raise ValueError("V65 expected 70 jobs per stage")
    queue, records = deque(), []
    for system, activation, variant, candidate, seed in jobs:
        folder = output / system / activation / variant / candidate / str(seed)
        if reusable(folder, root, config_path, code_path):
            records.append({"system": system, "activation": activation,
                            "variant": variant, "candidate": candidate,
                            "seed": seed, "exit_code": 0, "status": "VERIFIED_REUSE"})
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"V65 incomplete existing run: {folder}")
        else:
            queue.append((system, activation, variant, candidate, seed))
    logs = output / "logs" / stage
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    started = time.perf_counter()
    while queue or active:
        for slot, device in enumerate(devices):
            if slot in active or not queue:
                continue
            system, activation, variant, candidate, seed = queue.popleft()
            label = f"{system}_{activation}_{variant}_{candidate}_{seed}"
            log_path = logs / f"{label}.log"
            log = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                               CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_equal_search_v65",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--candidate", candidate,
                       "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[slot] = (process, label, log, log_path, system, activation,
                            variant, candidate, seed)
            print(f"START {label} GPU {device}", flush=True)
        for slot, task in list(active.items()):
            process, label, log, log_path, system, activation, variant, candidate, seed = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            records.append({"system": system, "activation": activation,
                            "variant": variant, "candidate": candidate,
                            "seed": seed, "exit_code": code,
                            "device": devices[slot], "log": str(log_path),
                            "status": "PROCESS_PASS" if code == 0 else "PROCESS_FAIL"})
            del active[slot]
            print(f"DONE {label} exit={code}", flush=True)
        if queue or active:
            time.sleep(2)
    report = {
        "status": f"LRKZ_V65_{stage.upper()}_PROCESSES_COMPLETE",
        "stage": stage, "expected_jobs": 70, "finished_jobs": len(records),
        "passed_processes": sum(row["exit_code"] == 0 for row in records),
        "failed_processes": sum(row["exit_code"] != 0 for row in records),
        "wall_sec": time.perf_counter() - started,
        "config_sha256": sha(config_path),
        "training_code_sha256": sha(code_path),
        "selection_sha256": sha(selection_path) if stage == "final" else None,
        "test_or_holdout_used_for_selection": False,
        "rows": records,
    }
    report_path = output / f"{stage}_launch_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_processes"] != 70:
        raise RuntimeError(f"V65 {stage} has failed jobs; inspect logs")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--stage", choices=("pilot", "final"), required=True)
    args = parser.parse_args()
    result = launch(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                    args.out.resolve(), args.devices.split(","), args.stage)
    print(json.dumps({key: result[key] for key in
                      ("status", "expected_jobs", "passed_processes", "failed_processes")},
                     indent=2))


if __name__ == "__main__":
    main()
