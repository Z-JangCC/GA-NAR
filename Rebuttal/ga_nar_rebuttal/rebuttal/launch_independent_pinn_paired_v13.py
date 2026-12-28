"""Launch the nine locked PINN jobs with one process per GPU."""
from __future__ import annotations
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from rebuttal.run_e06_joint_operator import ROOT, sha

MANIFEST = ROOT / "configs/gypj_e06_independent_pinn_paired_locked_v13.json"
HOLDOUT = ROOT / "configs/gypj_e06_independent_pinn_paired_holdout_locked_v13.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_HOLDOUT_V13/label_quality.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_V13"
GPUS = Queue()
for gpu in (0, 1, 5):
    GPUS.put(gpu)

def run(mode, seed):
    folder = OUTPUT / mode / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    gpu = GPUS.get()
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{ROOT}:{ROOT.parent.parent}:{env.get('PYTHONPATH', '')}"
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        command = [sys.executable, "-m", "rebuttal.run_independent_pinn_paired_v13",
                   "--manifest", str(MANIFEST), "--out", str(OUTPUT),
                   "--mode", mode, "--seed", str(seed), "--device", f"cuda:{gpu}"]
        log = OUTPUT / "_logs" / f"{mode}_{seed}.log"
        print(f"START {mode}/{seed} cuda:{gpu}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            raise RuntimeError(f"{mode}/{seed} failed: {log}")
        print(f"DONE {mode}/{seed}", flush=True)
    finally:
        GPUS.put(gpu)

def main():
    manifest, holdout, quality = [json.loads(path.read_text()) for path in (MANIFEST, HOLDOUT, QUALITY)]
    if (manifest["status"] != "LOCKED_E06_INDEPENDENT_PINN_THREE_WAY_V13" or
            holdout["status"] != "LOCKED_INDEPENDENT_PINN_PAIRED_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(MANIFEST) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("PINN experiment/holdout lock differs")
    (OUTPUT / "_logs").mkdir(parents=True, exist_ok=True)
    jobs = [(mode, seed) for mode in manifest["config"]["modes"]
            for seed in manifest["config"]["seeds"]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        errors = []
        for future in as_completed(pool.submit(run, *job) for job in jobs):
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError(f"PINN matrix failures: {errors}")
    print("PASS nine paired PINN jobs", flush=True)

if __name__ == "__main__":
    main()
