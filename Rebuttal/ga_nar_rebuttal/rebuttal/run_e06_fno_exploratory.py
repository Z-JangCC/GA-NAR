"""Train a same-release Heat FNO comparator for exploratory E06 evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from ganar.data import load_dataset
from ganar.models.fno import FourierNeuralOperatorBaseline
from ganar.systems import make_system
from ganar.training import train_model, cast_evaluation_model_fp64


STATUS = "EXPLORATORY_E06_FNO_RELEASE_PROTOCOL_NOT_PAPER_CLAIM"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(release: Path, out: Path, seed: int, epochs: int, device: str) -> dict:
    release, out = release.resolve(), out.resolve()
    os.environ["GANAR_DEVICE"] = device
    torch.manual_seed(seed)
    np.random.seed(seed)
    bundle = load_dataset("nonlinear_heat_fem")
    train_idx, val_idx, test_idx = (bundle.split[name] for name in ("train", "val", "test"))
    model = FourierNeuralOperatorBaseline(bundle.x.shape[1], bundle.y.shape[1],
                                          q_mean=bundle.q_stats.mean,
                                          q_scale=bundle.q_stats.scale)
    started = time.perf_counter()
    train = train_model(model, bundle.x[train_idx], bundle.y[train_idx],
                        bundle.x[val_idx], bundle.y[val_idx], epochs=epochs,
                        seed=seed, order_namespace="e06_fno_release_exploratory")
    model = cast_evaluation_model_fp64(model)
    model.to(torch.device(device)).eval()
    with torch.no_grad():
        prediction_std = model(torch.as_tensor(bundle.x[test_idx], dtype=torch.float64,
                                               device=device)).cpu().numpy()
    target_std = bundle.y[test_idx]
    prediction = bundle.z_stats.inverse(prediction_std)
    target = bundle.z[test_idx]
    system = make_system("nonlinear_heat_fem")
    residuals = [float(np.linalg.norm(system.residual(pred, q)) /
                       math.sqrt(system.state_dimension))
                 for pred, q in zip(prediction, bundle.q[test_idx])]
    run_dir = out / "nonlinear_heat_fem" / "fno" / str(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    vectors = run_dir / "predictions_test.npz"
    np.savez_compressed(vectors, test_index=test_idx, prediction_std=prediction_std,
                        physical_prediction=prediction, physical_target=target)
    checkpoint = run_dir / "checkpoint.pt"
    torch.save({"state_dict": model.state_dict(), "system": "nonlinear_heat_fem",
                "model": "fno", "seed": seed, "status": STATUS}, checkpoint)
    metrics = {"status": STATUS, "protocol": "ganar-optimized-final-v1",
               "system": "nonlinear_heat_fem", "model": "fno", "seed": seed,
               "dataset_sha256": sha(release / "data_store/processed/nonlinear_heat_fem/dataset.npz"),
               "test_used_for_selection": False, "paper_faithful_result": False,
               "epochs": epochs, "best_val": train["best_val"],
               "best_epoch": train["best_epoch"], "training_wall_sec": time.perf_counter() - started,
               "standardized_test_mse": float(np.mean((prediction_std - target_std) ** 2)),
               "physical_residual_mean": float(np.mean(residuals)),
               "physical_residual_sample_sd": float(np.std(residuals, ddof=1)),
               "real_scalar_parameter_count": int(model.real_scalar_parameter_count),
               "input_representation": "analytic FNO source field plus grid coordinates",
               "additional_physics_calls": 0,
               "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors),
               "claim_boundary": "Same-release Heat-only FNO comparator; not a three-system fair baseline and not a paper-faithful GA-NAR claim.",
               "train_summary": train}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA is required for the exploratory FNO run")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))
    print(json.dumps(run(args.release, args.out, args.seed, args.epochs, args.device), indent=2, default=str))


if __name__ == "__main__":
    main()
