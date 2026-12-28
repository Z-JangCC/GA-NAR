"""Verify V10 checkpoints using only original validation and train geometry."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_g1_physics_regularized_v10 import STATUS, sha


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/g1_physics_regularized_v10.json"
    config = json.loads(config_path.read_text())
    dataset_path = root / config["dataset"]
    target_path = root / config["geometry_targets"]
    target_verification_path = root / config["target_verification"]
    holdout_quality_path = root / config["independent_holdout_quality"]
    reference_path = root / config["reference_v9_verification"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        train, val = dataset["train"].astype(int), dataset["val"].astype(int)
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
        retained, removed = (dataset[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = dataset["fixed_output_values"]
    with np.load(target_path, allow_pickle=False) as targets:
        indices, rho_target, pi_target, projector = (targets[key] for key in
                                                     ("center_indices", "rho", "pi", "projector"))
    holdout_quality = json.loads(holdout_quality_path.read_text())
    if (holdout_quality["status"] != "PASS_G1_IEEE_V10_INDEPENDENT_REAL_SOLVER_HOLDOUT_NOT_EVALUATED" or
            holdout_quality["model_evaluation_started"] or
            config["independent_holdout_used_for_training_or_selection"] or
            config["original_test_used_for_training_or_selection"]):
        raise ValueError("V10 holdout was used before training verification")
    system = make_system("ieee118_acpf")
    x_val = ((q[val] - q_mean) / q_scale).astype(np.float64)
    y_val = ((z[val] - z_mean) / z_scale).astype(np.float32)
    x_center = ((q[indices] - q_mean) / q_scale).astype(np.float64)
    rows = []
    for seed in config["seeds"]:
        folder = root / "rebuttal_runs/G1_PHYSICS_REGULARIZED_V10" / str(seed)
        metrics_path, checkpoint = folder / "metrics.json", folder / "checkpoint.pt"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["status"] != STATUS or metrics["seed"] != seed or
                metrics["protocol_id"] != config["protocol_id"] or
                metrics["source_hashes"]["config"] != sha(config_path) or
                metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                metrics["source_hashes"]["geometry_targets"] != sha(target_path) or
                metrics["source_hashes"]["target_verification"] != sha(target_verification_path) or
                metrics["source_hashes"]["holdout_quality"] != sha(holdout_quality_path) or
                metrics["source_hashes"]["reference_v9"] != sha(reference_path) or
                metrics["source_hashes"]["checkpoint"] != sha(checkpoint) or
                metrics["source_hashes"]["torch_physics_code"] != sha(root / "rebuttal/torch_ieee_residual.py") or
                metrics["source_hashes"]["code"] != sha(root / "rebuttal/run_g1_physics_regularized_v10.py") or
                metrics["original_test_evaluated"] or
                metrics["independent_holdout_evaluated"] or metrics["test_used_for_selection"] or
                metrics["paper_faithful_result"] or metrics["geometry_targets_certified"] or
                metrics["physical_residual_squared_weight"] != .05 or
                metrics["train_count"] != len(train) or
                metrics["validation_count"] != len(val) or
                metrics["geometry_target_count"] != len(indices)):
            raise ValueError(f"V10 training artifact is incomplete: {folder}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["status"] != STATUS or payload["seed"] != seed:
            raise ValueError("V10 checkpoint identity differs")
        model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"])
        model = model.double().eval()
        with torch.no_grad():
            val_pred = model(torch.as_tensor(x_val)).numpy()
            _, aux = model(torch.as_tensor(x_center), return_aux=True)
            rho_pred, pi_pred = aux["rho"].numpy(), aux["pi"].numpy()
        mse = float(np.mean((val_pred - y_val) ** 2))
        physical = val_pred * z_scale + z_mean
        full = np.empty((len(val), 181), dtype=float)
        full[:, retained], full[:, removed] = physical, fixed
        residual = float(np.mean([
            np.linalg.norm(system.residual(state, parameter)) /
            math.sqrt(system.state_dimension)
            for state, parameter in zip(full, q[val])]))
        rho_mse = float(np.mean((rho_pred - rho_target) ** 2))
        pi_hellinger = float(.5 * np.mean(np.sum(
            (np.sqrt(pi_pred) - np.sqrt(pi_target)) ** 2, axis=1)))
        if (not np.isclose(mse, metrics["best_val_mse"], rtol=0, atol=1e-10) or
                not np.isclose(residual, metrics["validation_physical_residual_mean"],
                               rtol=0, atol=1e-10) or
                not np.isclose(rho_mse, metrics["train_center_rho_target_mse"],
                               rtol=0, atol=1e-10) or
                not np.isclose(pi_hellinger, metrics["train_center_pi_target_hellinger"],
                               rtol=0, atol=1e-10)):
            raise ValueError(f"V10 validation or train-target replay differs: {folder}")
        rows.append({"seed": seed, "validation_mse": mse,
                     "validation_physical_residual_mean": residual,
                     "train_center_rho_target_mse": rho_mse,
                     "train_center_pi_target_hellinger": pi_hellinger,
                     "best_epoch": metrics["best_epoch"],
                     "training_wall_sec": metrics["training_wall_sec"],
                     "trainable_parameters": metrics["trainable_parameters"],
                     "metrics_sha256": sha(metrics_path),
                     "checkpoint_sha256": sha(checkpoint)})
    report = {"status": "PASS_G1_IEEE_V10_PHYSICS_TRAINING_VALIDATION_ONLY",
              "jobs": len(rows), "seeds": config["seeds"],
              "rows": rows,
              "original_test_evaluated": False,
              "independent_holdout_evaluated": False,
              "paper_faithful_result": False,
              "source_hashes": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "geometry_targets": sha(target_path),
                                "holdout_quality": sha(holdout_quality_path),
                                "code": sha(Path(__file__))},
              "scope": "All three frozen V10 checkpoints replay on original validation states and train-only geometry targets, with independent NumPy physical residuals. No original test or new holdout model outcome was used for selection."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "original_test_evaluated": report["original_test_evaluated"],
                      "independent_holdout_evaluated": report["independent_holdout_evaluated"]}, indent=2))


if __name__ == "__main__":
    main()
