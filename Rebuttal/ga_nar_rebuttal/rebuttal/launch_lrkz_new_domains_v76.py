"""Launch all 54 matched models across the three newly implemented systems."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from rebuttal.build_lrkz_cross_system_data_v74 import sha


def launch(root: Path, config_path: Path, data_root: Path,
           geometry_root: Path, output: Path, devices: list[str]) -> dict:
    config = json.loads(config_path.read_text())
    jobs = deque((system, activation, variant, seed)
                 for system in config["systems"]
                 for activation in config["activations"]
                 for variant in config["variants"]
                 for seed in config["seeds"])
    if (len(jobs) != 54 or len(devices) != len(set(devices)) or
            config["protocol_id"] != "LRKZ_THREE_NEW_CROSS_DOMAIN_EQUILIBRIA_V76"):
        raise ValueError("V76 training matrix or devices invalid")
    runner = root / "rebuttal/train_lrkz_new_domains_v76.py"
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active, rows = {}, []
    started = time.perf_counter()
    while jobs or active:
        for slot, gpu in enumerate(devices):
            if slot in active or not jobs:
                continue
            system, activation, variant, seed = jobs.popleft()
            label = f"{system}_{activation}_{variant}_{seed}"
            folder = output / system / activation / variant / str(seed)
            if (folder / "checkpoint.pt").is_file() and (folder / "metrics.json").is_file():
                metric = json.loads((folder / "metrics.json").read_text())
                if (metric["status"] == "LRKZ_V76_NEW_DOMAIN_MATCHED_VALIDATION_CHECKPOINT" and
                        metric["epochs_completed"] == config["training"]["epochs"] and
                        metric["source_hashes"]["config"] == sha(config_path) and
                        metric["source_hashes"]["runner"] == sha(runner) and
                        metric["source_hashes"]["checkpoint"] == sha(folder / "checkpoint.pt")):
                    rows.append({"label": label, "exit_code": 0, "status": "VERIFIED_REUSE"})
                    continue
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(folder)
            log_path = logs / f"{label}.log"
            stream = log_path.open("w")
            environment = dict(os.environ, PYTHONPATH=f"{root.parent.parent / 'GA_NAR_LW_LATEST_REPRO_RELEASE'}:{root}",
                               CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.train_lrkz_new_domains_v76",
                       "--root", str(root), "--config", str(config_path),
                       "--data-root", str(data_root), "--geometry-root", str(geometry_root),
                       "--out", str(output), "--system", system,
                       "--activation", activation, "--variant", variant,
                       "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=root.parent.parent, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT)
            active[slot] = (process, label, stream, log_path)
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
    report = {"status": "LRKZ_V76_ALL_NEW_DOMAIN_TRAININGS_COMPLETE",
              "expected_jobs": 54, "finished_jobs": len(rows),
              "passed_jobs": sum(row["exit_code"] == 0 for row in rows),
              "failed_jobs": sum(row["exit_code"] != 0 for row in rows),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path), "runner": sha(runner)},
              "rows": rows}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed_jobs"] != 54:
        raise RuntimeError("V76 new-domain training incomplete")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "data-root", "geometry-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    report = launch(args.root.resolve(), args.config.resolve(), args.data_root.resolve(),
                    args.geometry_root.resolve(), args.out.resolve(), args.devices.split(","))
    print(json.dumps({key: report[key] for key in
                      ("status", "passed_jobs", "failed_jobs")}, indent=2))


if __name__ == "__main__":
    main()
