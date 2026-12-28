"""Run the locked IEEE exact-local attribution matrix."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .local_physics_attribution import VARIANTS


def run_one(variant, seed, gpu, root, epochs):
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "PYTHONPATH": "."})
    cmd = ["python", "-m", "ganar_lw_independent.local_physics_attribution",
           "--system", "ieee118_acpf", "--activation", "relu", "--variant", variant,
           "--seed", str(seed), "--epochs", str(epochs), "--output-root", str(root),
           "--evaluate-test"]
    process = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(f"{variant}/{seed}: {process.stdout}\n{process.stderr}")
    path = root / "ieee118_acpf" / "relu" / variant / str(seed) / "metrics.json"
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("ganar_lw_exact_local_attribution"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    gpus = [int(item) for item in args.gpus.split(",")]
    specs = [(variant, seed) for variant in VARIANTS for seed in (0, 1, 2)]
    rows = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(run_one, variant, seed, gpus[i % len(gpus)],
                               args.root, args.epochs)
                   for i, (variant, seed) in enumerate(specs)]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(row["variant"], row["seed"], row["val_mse"], row["test_mse"],
                  flush=True)
    rows.sort(key=lambda row: (row["variant"], row["seed"]))
    (args.root / "all_runs.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
