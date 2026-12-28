"""Run six prelocked Softplus scale jobs on separate GPUs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from rebuttal.run_e06_joint_operator import ROOT, sha


SUITE = ROOT / "configs/gypj_e06_ieee_softplus_scale_locked_v6.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_softplus_holdout_locked_v6.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_HOLDOUT_V6/label_quality.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_V6"
GPUS = (1, 2, 3, 4, 6, 7)


def run(job):
    mode, seed, manifest, gpu = job
    folder = OUTPUT / mode / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    log = OUTPUT / "_logs" / f"{mode}_{seed}.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}:{ROOT.parent.parent}:{env.get('PYTHONPATH', '')}"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    command = [sys.executable, "-m", "rebuttal.run_e06_ieee_softplus_scale_v6",
               "--manifest", str(manifest), "--out", str(OUTPUT),
               "--mode", mode, "--seed", str(seed), "--device", f"cuda:{gpu}"]
    print(f"START {mode}/{seed} cuda:{gpu}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"FAILED {mode}/{seed}; see {log}")
    print(f"DONE {mode}/{seed}", flush=True)


def main():
    suite, holdout, quality = (json.loads(path.read_text())
                               for path in (SUITE, HOLDOUT, QUALITY))
    if (suite["status"] != "LOCKED_E06_IEEE_SOFTPLUS_SCALE_V6_BEFORE_TRAINING" or
            holdout["status"] != "LOCKED_IEEE_SOFTPLUS_SCALE_HOLDOUT_UNEVALUATED" or
            quality["status"] != "LOWLABEL_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("Softplus scale suite/holdout not locked")
    jobs = []
    for entry in suite["entries"]:
        manifest = ROOT / entry["path"]
        if sha(manifest) != entry["sha256"]:
            raise ValueError(f"manifest changed: {manifest}")
        for seed in suite["seeds"]:
            jobs.append((entry["mode"], seed, manifest, GPUS[len(jobs)]))
    if len(jobs) != 6:
        raise ValueError("incomplete Softplus scale matrix")
    (OUTPUT / "_logs").mkdir(parents=True, exist_ok=True)
    errors = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for future in as_completed(pool.submit(run, job) for job in jobs):
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError(f"{len(errors)} Softplus scale jobs failed: {errors}")
    print("PASS six locked Softplus scale jobs", flush=True)


if __name__ == "__main__":
    main()
