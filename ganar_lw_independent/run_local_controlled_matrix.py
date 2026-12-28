"""Run the reviewer-facing local-physics controlled ablation matrix."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


SETTINGS = (
    ("ieee118_acpf", "relu"),
    ("ieee118_acpf", "gelu"),
    ("ieee118_acpf", "swiglu"),
    ("kuramoto64", "relu"),
    ("kuramoto64", "gelu"),
    ("nonlinear_heat_fem", "relu"),
    ("nonlinear_heat_fem", "softplus"),
)
VARIANTS = ("physical_local", "prediction_only", "shuffled_local", "uniform_local")
SEEDS = (0, 1, 2)


def _launch(spec, output_root, epochs, gpu):
    system, _activation, variant, seed = spec
    model_name = "ganar_swiglu" if _activation == "swiglu" else f"ganar_{_activation}"
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu),
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": "."})
    cmd = ["python", "-m", "ganar_lw_independent.run_one",
           "--system", system, "--model", model_name, "--seed", str(seed),
           "--epochs", str(epochs), "--device", "cuda",
           "--output-root", str(output_root), "--local-variant", variant,
           "--no-ridge-adapter"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"{system}/{variant}/seed{seed} failed:\n{proc.stdout}\n{proc.stderr}")
    path = Path(output_root) / "results" / system / variant / model_name / str(seed) / "metrics.json"
    row = json.loads(path.read_text())
    row["activation_label"] = _activation
    path.write_text(json.dumps(row, indent=2, default=str))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="ganar_lw_local_controlled")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--settings", default=None,
                        help="comma-separated system:activation pairs")
    args = parser.parse_args()
    settings = SETTINGS if args.settings is None else tuple(
        tuple(item.split(":", 1)) for item in args.settings.split(",")
    )
    specs = [(system, activation, variant, seed)
             for system, activation in settings
             for variant in VARIANTS for seed in SEEDS]
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(_launch, spec, args.output_root, args.epochs,
                            gpus[i % len(gpus)]) for i, spec in enumerate(specs)]
        for job in as_completed(jobs):
            row = job.result()
            rows.append(row)
            print(row["system"], row["activation_label"], row["local_variant"],
                  row["seed"], row["mse_std"], flush=True)
    rows.sort(key=lambda r: (r["system"], r["activation_label"],
                             r["local_variant"], r["seed"]))
    (Path(args.output_root) / "all_runs.json").write_text(
        json.dumps(rows, indent=2, default=str))


if __name__ == "__main__":
    main()
