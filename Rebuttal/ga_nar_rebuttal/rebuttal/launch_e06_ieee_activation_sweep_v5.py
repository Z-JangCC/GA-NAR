"""Run the locked IEEE activation sweep with bounded GPU concurrency."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

from rebuttal.run_e06_joint_operator import ROOT, sha


SUITE = ROOT / "configs/gypj_e06_ieee_activation_sweep_locked_v5.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_activation_holdout_locked_v5.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_HOLDOUT_V5/label_quality.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_SWEEP_V5"
GPUS = (1, 2, 3, 4, 6, 7)
GPU_QUEUE = Queue()
for gpu_index in GPUS:
    GPU_QUEUE.put(gpu_index)


def run(job):
    activation, mode, seed, manifest = job
    folder = OUTPUT / activation / mode / str(seed)
    if folder.exists():
        raise FileExistsError(f"preexisting run requires manual audit: {folder}")
    log = OUTPUT / "_logs" / f"{activation}_{mode}_{seed}.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}:{ROOT.parent.parent}:{env.get('PYTHONPATH', '')}"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    command = [sys.executable, "-m", "rebuttal.run_e06_ieee_activation_sweep_v5",
               "--manifest", str(manifest), "--out", str(OUTPUT),
               "--activation", activation, "--mode", mode,
               "--seed", str(seed), "--device", "pending"]
    gpu = GPU_QUEUE.get()
    command[-1] = f"cuda:{gpu}"
    print(f"START {activation}/{mode}/{seed} cuda:{gpu}", flush=True)
    try:
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, check=False)
    finally:
        GPU_QUEUE.put(gpu)
    if result.returncode:
        raise RuntimeError(f"FAILED {activation}/{mode}/{seed}; see {log}")
    print(f"DONE {activation}/{mode}/{seed}", flush=True)
    return folder


def main():
    suite = json.loads(SUITE.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(QUALITY.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_ACTIVATION_SWEEP_V5_BEFORE_TRAINING" or
            holdout["status"] != "LOCKED_IEEE_ACTIVATION_SWEEP_HOLDOUT_UNEVALUATED" or
            quality["status"] != "LOWLABEL_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("activation cohort or holdout is not locked")
    jobs = []
    for entry in suite["entries"]:
        manifest = ROOT / entry["path"]
        if sha(manifest) != entry["sha256"]:
            raise ValueError(f"activation manifest changed: {manifest}")
        for seed in (0, 1, 2):
            jobs.append((entry["activation"], entry["mode"], seed, manifest))
    if len(jobs) != 27:
        raise ValueError("incomplete activation matrix")
    (OUTPUT / "_logs").mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=len(GPUS)) as pool:
        for future in as_completed(pool.submit(run, job) for job in jobs):
            try:
                future.result()
            except Exception as exc:
                failures.append(str(exc))
                print(str(exc), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} activation jobs failed: {failures}")
    print("PASS 27 locked activation jobs", flush=True)


if __name__ == "__main__":
    main()
