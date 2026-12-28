"""Finish the six shared backbones and eighteen matched adapter pilot arms."""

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


def execute_phase(workspace: Path, root: Path, cfg_path: Path,
                  output: Path, devices: list[str], phase: str) -> dict:
    cfg = json.loads(cfg_path.read_text())
    jobs = deque((system, activation, variant, seed)
                 for system, activations in cfg["systems"].items()
                 for activation in activations
                 for variant in (cfg["variants"] if phase == "adapter" else ["physics_true"])
                 for seed in cfg["seeds"])
    expected = 18 if phase == "adapter" else 6
    if len(jobs) != expected:
        raise ValueError("V119 pilot job count invalid")
    runner_path = root / "rebuttal/train_lrkz_shared_backbone_v119.py"
    log_dir = output / "logs" / phase
    log_dir.mkdir(parents=True, exist_ok=True)
    active, rows = {}, []
    started = time.perf_counter()
    while jobs or active:
        for slot, gpu in enumerate(devices):
            if slot in active or not jobs:
                continue
            system, activation, variant, seed = jobs.popleft()
            label = f"{system}_{activation}_{variant}_{seed}"
            folder = (output / ("backbones" if phase == "backbone" else "adapters") /
                      system / activation /
                      (str(seed) if phase == "backbone" else f"{variant}/{seed}"))
            metric_path, ckpt_path = folder / "metrics.json", folder / "checkpoint.pt"
            expected_status = ("LRKZ_V119_SHARED_BACKBONE_TRAINED" if phase == "backbone"
                               else "LRKZ_V119_SHARED_FROZEN_BACKBONE_ADAPTER_TRAINED")
            if metric_path.is_file() and ckpt_path.is_file():
                metric = json.loads(metric_path.read_text())
                if (metric["status"] == expected_status and
                        metric["source_hashes"]["config"] == sha(cfg_path) and
                        metric["source_hashes"]["code"] == sha(runner_path) and
                        metric["source_hashes"]["checkpoint"] == sha(ckpt_path)):
                    rows.append({"label": label, "status": "VERIFIED_REUSE", "exit_code": 0})
                    continue
            if folder.exists() and any(folder.iterdir()):
                raise FileExistsError(folder)
            stream = (log_dir / f"{label}.log").open("w")
            env = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.train_lrkz_shared_backbone_v119",
                       "--phase", phase, "--workspace", str(workspace),
                       "--root", str(root), "--config", str(cfg_path),
                       "--out", str(output), "--system", system,
                       "--activation", activation, "--seed", str(seed),
                       "--variant", variant, "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=env,
                                       stdout=stream, stderr=subprocess.STDOUT)
            active[slot] = process, label, stream
            print(f"START {phase} {label} GPU {gpu}", flush=True)
        for slot, (process, label, stream) in list(active.items()):
            return_code = process.poll()
            if return_code is None:
                continue
            stream.close()
            rows.append({"label": label, "status": "PASS" if return_code == 0 else "FAIL",
                         "exit_code": return_code})
            del active[slot]
            print(f"DONE {phase} {label} exit={return_code}", flush=True)
        if jobs or active:
            time.sleep(2)
    result = {"status": f"LRKZ_V119_{phase.upper()}_PHASE_COMPLETE",
              "expected": expected, "finished": len(rows),
              "passed": sum(row["exit_code"] == 0 for row in rows),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(cfg_path),
                                "trainer": sha(root / "rebuttal/train_lrkz_shared_backbone_v119.py")},
              "rows": rows}
    (output / f"{phase}_launch_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["passed"] != expected:
        raise RuntimeError(f"V119 {phase} phase incomplete")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", required=True)
    args = parser.parse_args()
    common = (args.workspace.resolve(), args.root.resolve(),
              args.config.resolve(), args.out.resolve(), args.devices.split(","))
    execute_phase(*common, "backbone")
    result = execute_phase(*common, "adapter")
    print(json.dumps({"status": result["status"], "passed": result["passed"]}))


if __name__ == "__main__":
    main()
