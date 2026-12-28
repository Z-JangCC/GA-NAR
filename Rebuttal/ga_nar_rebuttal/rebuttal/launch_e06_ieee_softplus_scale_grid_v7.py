"""Run the 24 newly trained V7 Softplus grid jobs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from rebuttal.run_e06_joint_operator import ROOT, sha


SUITE = ROOT / "configs/gypj_e06_ieee_softplus_scale_grid_locked_v7.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_softplus_grid_holdout_locked_v7.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_GRID_HOLDOUT_V7/label_quality.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_GRID_V7"
GPUS = (1, 2, 3, 4, 6, 7)
NEW_SCALES = (0.001, 0.003, 0.005, 0.03)


def run(job):
    scale, mode, seed, manifest, gpu = job
    folder = OUTPUT / str(scale).replace(".", "p") / mode / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    log = OUTPUT / "_logs" / f"{scale}_{mode}_{seed}.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}:{ROOT.parent.parent}:{env.get('PYTHONPATH', '')}"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    command = [sys.executable, "-m", "rebuttal.run_e06_ieee_softplus_scale_grid_v7",
               "--manifest", str(manifest), "--out", str(OUTPUT),
               "--scale", str(scale), "--mode", mode, "--seed", str(seed),
               "--device", f"cuda:{gpu}"]
    print(f"START {scale}/{mode}/{seed} cuda:{gpu}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"FAILED {scale}/{mode}/{seed}: {log}")
    print(f"DONE {scale}/{mode}/{seed}", flush=True)


def main():
    suite, holdout, quality = (json.loads(path.read_text())
                               for path in (SUITE, HOLDOUT, QUALITY))
    if (suite["status"] != "LOCKED_E06_IEEE_SOFTPLUS_SCALE_GRID_V7_BEFORE_TRAINING" or
            holdout["status"] != "LOCKED_IEEE_SOFTPLUS_SCALE_GRID_HOLDOUT_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V7 suite/holdout not locked")
    entries = {(entry["scale"], entry["mode"]): ROOT / entry["path"]
               for entry in suite["entries"]}
    jobs = []
    for scale in NEW_SCALES:
        for mode in ("physics", "noaux"):
            manifest = entries[(scale, mode)]
            if sha(manifest) != next(entry["sha256"] for entry in suite["entries"]
                                    if entry["scale"] == scale and entry["mode"] == mode):
                raise ValueError(f"V7 manifest changed: {manifest}")
            for seed in (0, 1, 2):
                jobs.append((scale, mode, seed, manifest, GPUS[len(jobs) % len(GPUS)]))
    if len(jobs) != 24:
        raise ValueError("incomplete V7 new-scale matrix")
    (OUTPUT / "_logs").mkdir(parents=True, exist_ok=True)
    errors = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for future in as_completed(pool.submit(run, job) for job in jobs):
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError(f"{len(errors)} V7 jobs failed: {errors}")
    print("PASS 24 new V7 scale jobs", flush=True)


if __name__ == "__main__":
    main()
