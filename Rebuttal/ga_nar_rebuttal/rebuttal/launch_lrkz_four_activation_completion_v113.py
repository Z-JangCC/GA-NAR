"""Launch the 45 missing four-activation P/R/exact-U V113 checkpoints."""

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
    source = json.loads((root / "configs/lrkz_exact_trace_training_v99.json").read_text())
    expected = {(system, activation) for system, acts in source["systems"].items()
                for activation in acts}
    new = {(system, activation) for system, acts in config["systems"].items()
           for activation in acts}
    full = {(system, activation) for system in source["systems"]
            for activation in ("relu", "gelu", "softplus", "swiglu")}
    jobs = deque((system, activation, variant, seed)
                 for system, acts in config["systems"].items()
                 for activation in acts for variant in config["variants"]
                 for seed in config["seeds"])
    if (config["study_id"] != "LRKZ_V113_FOUR_ACTIVATION_EXACT_U_COMPLETION" or
            expected | new != full or expected & new or
            config["variants"] != source["variants"] or
            config["seeds"] != source["seeds"] or
            config["stage_a"] != source["stage_a"] or
            config["stage_b"] != source["stage_b"] or
            len(jobs) != 45 or not devices or len(devices) != len(set(devices))):
        raise ValueError("V113 completion does not match V99 training protocol")
    runner = root / "rebuttal/train_lrkz_exact_trace_v99.py"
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
                if (metric["status"] == "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" and
                        metric["source_hashes"]["config"] == sha(config_path) and
                        metric["source_hashes"]["training_code"] == sha(runner) and
                        metric["source_hashes"]["checkpoint"] == sha(checkpoint_path)):
                    rows.append({"label": label, "status": "VERIFIED_REUSE", "exit_code": 0})
                    continue
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(folder)
            stream = (logs / f"{label}.log").open("w")
            env = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.train_lrkz_exact_trace_v99",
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
            rows.append({"label": label, "status": "PASS" if code == 0 else "FAIL",
                         "exit_code": code})
            del active[slot]
            print(f"DONE {label} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    report = {"status": "LRKZ_V113_FOUR_ACTIVATION_COMPLETION_TRAINING_DONE",
              "models": len(rows), "passed": sum(row["exit_code"] == 0 for row in rows),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path),
                                "original_config": sha(root / "configs/lrkz_exact_trace_training_v99.json"),
                                "trainer": sha(runner)},
              "rows": rows}
    (output / "launch_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed"] != 45:
        raise RuntimeError("V113 missing activation training incomplete")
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
