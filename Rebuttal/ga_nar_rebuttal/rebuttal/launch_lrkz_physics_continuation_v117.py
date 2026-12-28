"""Run the complete 18-model matched V117 development pilot."""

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
    cfg = json.loads(config_path.read_text())
    jobs = deque((system, activation, variant, seed)
                 for system, acts in cfg["systems"].items()
                 for activation in acts for variant in cfg["variants"]
                 for seed in cfg["seeds"])
    expected_jobs = len(jobs)
    if (cfg["protocol_id"] != "LRKZ_V117_MATCHED_PHYSICS_CONTINUATION_PILOT" or
            expected_jobs not in (9, 18) or
            not devices or len(devices) != len(set(devices))):
        raise ValueError("V117 pilot matrix invalid")
    runner = root / "rebuttal/train_lrkz_physics_continuation_v117.py"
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
            metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
            if metric_path.is_file() and checkpoint_path.is_file():
                metric = json.loads(metric_path.read_text())
                if (metric["status"] == "LRKZ_V117_MATCHED_PHYSICS_CONTINUATION_PILOT_MODEL" and
                        metric["source_hashes"]["config"] == sha(config_path) and
                        metric["source_hashes"]["code"] == sha(runner) and
                        metric["source_hashes"]["checkpoint"] == sha(checkpoint_path)):
                    rows.append({"label": label, "exit_code": 0, "status": "VERIFIED_REUSE"})
                    continue
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(folder)
            stream = (logs / f"{label}.log").open("w")
            env = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.train_lrkz_physics_continuation_v117",
                       "--workspace", str(workspace), "--root", str(root),
                       "--config", str(config_path), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--variant", variant, "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=env,
                                       stdout=stream, stderr=subprocess.STDOUT)
            active[slot] = process, label, stream
            print(f"START {label} GPU {gpu}", flush=True)
        for slot, (process, label, stream) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            stream.close()
            rows.append({"label": label, "exit_code": code,
                         "status": "PASS" if code == 0 else "FAIL"})
            del active[slot]
            print(f"DONE {label} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    report = {"status": "LRKZ_V117_MATCHED_PHYSICS_PILOT_TRAINED",
              "models": len(rows), "passed": sum(row["exit_code"] == 0 for row in rows),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path), "trainer": sha(runner)},
              "rows": rows}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed"] != expected_jobs:
        raise RuntimeError("V117 pilot incomplete")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    report = launch(args.workspace.resolve(), args.root.resolve(),
                    args.config.resolve(), args.out.resolve(),
                    args.devices.split(","))
    print(json.dumps({"models": report["models"], "passed": report["passed"]}))


if __name__ == "__main__":
    main()
