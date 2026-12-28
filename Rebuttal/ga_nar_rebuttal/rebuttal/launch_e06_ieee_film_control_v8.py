"""Run the three locked Softplus DeepONet FiLM controls."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from rebuttal.run_e06_joint_operator import ROOT, sha


MANIFEST = ROOT / "configs/gypj_e06_ieee_film_control_locked_v8.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_film_holdout_locked_v8.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FILM_HOLDOUT_V8/label_quality.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FILM_CONTROL_V8"
GPUS = (1, 2, 3)


def run(seed, gpu):
    log = OUTPUT / "_logs" / f"{seed}.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT}:{ROOT.parent.parent}:{env.get('PYTHONPATH', '')}"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "2"; env["MKL_NUM_THREADS"] = "2"
    command = [sys.executable, "-m", "rebuttal.run_e06_ieee_film_control_v8",
               "--manifest", str(MANIFEST), "--out", str(OUTPUT),
               "--seed", str(seed), "--device", f"cuda:{gpu}"]
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"FiLM seed {seed} failed: {log}")
    print(f"DONE FiLM/{seed}", flush=True)


def main():
    manifest = json.loads(MANIFEST.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(QUALITY.read_text())
    if (manifest["status"] != "LOCKED_E06_IEEE_SOFTPLUS_FILM_CONTROL_V8" or
            holdout["status"] != "LOCKED_IEEE_FILM_CONTROL_HOLDOUT_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or any(quality["exact_input_overlaps"].values())):
        raise ValueError("FiLM lock/holdout is not valid")
    (OUTPUT / "_logs").mkdir(parents=True, exist_ok=True)
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run, seed, gpu) for seed, gpu in zip((0, 1, 2), GPUS)]
        for future in as_completed(futures):
            try: future.result()
            except Exception as exc: errors.append(str(exc))
    if errors: raise RuntimeError(str(errors))
    print("PASS three FiLM jobs", flush=True)


if __name__ == "__main__":
    main()
