"""Validation-only effect audit of the revised layer-wise geometry path."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_e06_deeponet_h7 import sha


def residual_mean(prediction: np.ndarray, q: np.ndarray, z_mean: np.ndarray,
                  z_scale: np.ndarray, retained: np.ndarray, removed: np.ndarray,
                  fixed: np.ndarray) -> float:
    full = np.empty((len(prediction), 181), dtype=np.float64)
    full[:, retained] = prediction * z_scale + z_mean
    full[:, removed] = fixed
    system = make_system("ieee118_acpf")
    return float(np.mean([
        np.linalg.norm(system.residual(state, parameter)) /
        math.sqrt(system.state_dimension)
        for state, parameter in zip(full, q)]))


def audit(root: Path, output: Path) -> dict:
    config_path = root / "configs/g1_physics_regularized_v10.json"
    config = json.loads(config_path.read_text())
    dataset_path = root / config["dataset"]
    geometry_path = root / config["geometry_targets"]
    reference_path = root / "audits/g1_physics_training_v10_verification.json"
    reference = json.loads(reference_path.read_text())
    if (reference["status"] != "PASS_G1_IEEE_V10_PHYSICS_TRAINING_VALIDATION_ONLY" or
            reference["paper_faithful_result"]):
        raise ValueError("V10 training checkpoints are not validation-verified")
    with np.load(dataset_path, allow_pickle=False) as data:
        indices = data["val"].astype(int)
        q = data["q"][indices]
        z = data["z"][indices]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(geometry_path, allow_pickle=False) as geometry:
        projector = geometry["projector"]
    x = (q - q_mean) / q_scale
    target = (z - z_mean) / z_scale
    rows = []
    for seed in config["seeds"]:
        folder = root / "rebuttal_runs/G1_PHYSICS_REGULARIZED_V10" / str(seed)
        checkpoint, metrics_path = folder / "checkpoint.pt", folder / "metrics.json"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["seed"] != seed or
                metrics["source_hashes"]["checkpoint"] != sha(checkpoint)):
            raise ValueError(f"V10 checkpoint changed: seed {seed}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.double().eval()
        full, zero = [], []
        ratios = [[], [], [], []]
        rho, pi = [], []
        with torch.no_grad():
            for chunk in np.array_split(x, math.ceil(len(x) / 256)):
                xb = torch.as_tensor(chunk, dtype=torch.float64)
                prediction, auxiliary = model(xb, return_aux=True,
                                               return_diagnostics=True)
                full.append(prediction.numpy())
                rho.append(auxiliary["rho"].numpy())
                pi.append(auxiliary["pi"].numpy())
                for layer, info in enumerate(model.last_diagnostics):
                    base_rms = torch.sqrt(info["base_gate"].square().mean(dim=-1))
                    mod_rms = torch.sqrt(info["modulation"].square().mean(dim=-1))
                    ratios[layer].extend((mod_rms / (base_rms + 1e-12)).numpy().tolist())
                model.adapter_scale = 0.0
                zero.append(model(xb).numpy())
                model.adapter_scale = .01
        full_prediction = np.concatenate(full)
        zero_prediction = np.concatenate(zero)
        full_mse = float(np.mean((full_prediction - target) ** 2))
        zero_mse = float(np.mean((zero_prediction - target) ** 2))
        if abs(full_mse - metrics["best_val_mse"]) > 1e-10:
            raise ValueError(f"V10 full prediction failed validation replay: seed {seed}")
        full_residual = residual_mean(full_prediction, q, z_mean, z_scale,
                                      retained, removed, fixed)
        zero_residual = residual_mean(zero_prediction, q, z_mean, z_scale,
                                      retained, removed, fixed)
        if abs(full_residual - metrics["validation_physical_residual_mean"]) > 1e-10:
            raise ValueError(f"V10 full residual failed validation replay: seed {seed}")
        rows.append({"seed": seed, "full_validation_mse": full_mse,
                     "alpha_zero_validation_mse": zero_mse,
                     "full_validation_residual": full_residual,
                     "alpha_zero_validation_residual": zero_residual,
                     "full_minus_zero_mse": full_mse - zero_mse,
                     "full_minus_zero_residual": full_residual - zero_residual,
                     "mean_layer_modulation_ratio": [float(np.mean(values)) for values in ratios],
                     "rho_mean": float(np.mean(np.concatenate(rho))),
                     "rho_sample_sd": float(np.std(np.concatenate(rho), ddof=1)),
                     "pi_dominant_mean": float(np.mean(np.concatenate(pi)[:, 0])),
                     "pi_dominant_sample_sd": float(np.std(np.concatenate(pi)[:, 0], ddof=1)),
                     "checkpoint_sha256": sha(checkpoint),
                     "metrics_sha256": sha(metrics_path)})
    report = {"status": "GYPJ_V10_VALIDATION_GEOMETRY_PATH_EFFECT_AUDITED",
              "seeds": config["seeds"], "validation_count": len(q),
              "rows": rows,
              "full_mse_mean": statistics.mean(row["full_validation_mse"] for row in rows),
              "alpha_zero_mse_mean": statistics.mean(row["alpha_zero_validation_mse"] for row in rows),
              "full_residual_mean": statistics.mean(row["full_validation_residual"] for row in rows),
              "alpha_zero_residual_mean": statistics.mean(row["alpha_zero_validation_residual"] for row in rows),
              "full_mse_wins": sum(row["full_minus_zero_mse"] < 0 for row in rows),
              "full_residual_wins": sum(row["full_minus_zero_residual"] < 0 for row in rows),
              "original_test_used": False, "independent_holdout_used": False,
              "paper_faithful_result": False, "geometry_gate_certified": False,
              "source_hashes": {"dataset": sha(dataset_path),
                                "geometry_targets": sha(geometry_path),
                                "training_verification": sha(reference_path),
                                "code": sha(Path(__file__))},
              "scope": "Fixed-weight alpha-on/off validation diagnostic of the revised IEEE candidate. Zero-alpha is not a separately trained baseline; this audit cannot certify the failed geometry gate."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root.resolve(), args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "full_mse_mean", "alpha_zero_mse_mean",
                       "full_residual_mean", "alpha_zero_residual_mean",
                       "full_mse_wins", "full_residual_wins")}, indent=2))


if __name__ == "__main__":
    main()
