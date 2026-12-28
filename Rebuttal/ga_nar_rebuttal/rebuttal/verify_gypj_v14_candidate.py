"""Replay V14 validation predictions and train-only rho/pi target fits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_e06_deeponet_h7 import sha


def verify(root: Path, output: Path) -> dict:
    config = json.loads((root / "configs/gypj_v14_revised_candidate_v1.json").read_text())
    manifest_path = root / "configs/gypj_v14_revised_candidate_locked_v1.json"
    manifest = json.loads(manifest_path.read_text())
    dataset_path = root / config["dataset"]
    targets_path = root / config["geometry_targets"]
    gate_path = root / config["geometry_gate_summary"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        val = data["val"].astype(int)
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
    with np.load(targets_path, allow_pickle=False) as targets:
        centers, center_indices = targets["centers"], targets["center_indices"].astype(int)
        rho_target, pi_target, projector = targets["rho"], targets["pi"], targets["projector"]
    if not np.array_equal(centers, q[center_indices]):
        raise ValueError("V14 center/target mismatch")
    x_val = ((q[val] - q_mean) / q_scale).astype(np.float64)
    y_val = ((z[val] - z_mean) / z_scale).astype(np.float64)
    x_center = ((q[center_indices] - q_mean) / q_scale).astype(np.float64)
    rows = []
    for seed in manifest["seeds"]:
        folder = root / "rebuttal_runs/E06_GYPJ_V14_REVISED_CANDIDATE_V1" / str(seed)
        checkpoint, metrics_path = folder / "checkpoint.pt", folder / "metrics.json"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["status"] != "GYPJ_V14_REVISED_CANDIDATE_TRAINED_VALIDATION_SELECTED_HOLDOUT_UNREAD" or
                metrics["manifest_sha256"] != sha(manifest_path) or
                metrics["checkpoint_sha256"] != sha(checkpoint) or
                metrics["test_used_for_selection"] or metrics["holdout_used_for_selection"]):
            raise ValueError(f"V14 metadata/hash mismatch: seed {seed}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.double().eval()
        with torch.no_grad():
            predictions, rho, pi = [], [], []
            for chunk in np.array_split(x_val, max(1, len(x_val) // 256)):
                pred, aux = model(torch.as_tensor(chunk, dtype=torch.float64), return_aux=True)
                predictions.append(pred.numpy()); rho.append(aux["rho"].numpy()); pi.append(aux["pi"].numpy())
            center_aux = model(torch.as_tensor(x_center, dtype=torch.float64), return_aux=True)[1]
            center_rho, center_pi = center_aux["rho"], center_aux["pi"]
        prediction = np.concatenate(predictions)
        rho_pred = np.concatenate(rho)
        pi_pred = np.concatenate(pi)
        val_mse = float(np.mean((prediction - y_val) ** 2))
        center_rho = center_rho.numpy(); center_pi = center_pi.numpy()
        rho_fit = float(np.mean((center_rho - rho_target) ** 2))
        pi_fit = float(.5 * np.mean(np.sum((np.sqrt(np.clip(center_pi, 0, 1)) -
                                           np.sqrt(np.clip(pi_target, 0, 1))) ** 2, axis=1)))
        if abs(val_mse - metrics["best_validation_mse"]) > 2e-8 or not np.isfinite(rho_fit + pi_fit):
            raise ValueError(f"V14 validation replay failed: seed {seed}")
        rows.append({"seed": seed, "validation_mse": val_mse,
                     "train_center_rho_mse": rho_fit, "train_center_pi_hellinger": pi_fit,
                     "best_epoch": metrics["best_epoch"], "training_wall_sec": metrics["training_wall_sec"],
                     "checkpoint_sha256": sha(checkpoint), "metrics_sha256": sha(metrics_path)})
    report = {"status": "PASS_GYPJ_V14_VALIDATION_AND_TARGET_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows, "test_used": False, "holdout_used": False,
              "geometry_gate_certified": False, "paper_faithful_result": False,
              "mean_validation_mse": float(np.mean([row["validation_mse"] for row in rows])),
              "mean_rho_target_mse": float(np.mean([row["train_center_rho_mse"] for row in rows])),
              "mean_pi_target_hellinger": float(np.mean([row["train_center_pi_hellinger"] for row in rows])),
              "source_hashes": {"manifest": sha(manifest_path), "dataset": sha(dataset_path),
                                "targets": sha(targets_path), "gate": sha(gate_path),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root.resolve(), args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "mean_validation_mse", "mean_rho_target_mse",
                       "mean_pi_target_hellinger")}, indent=2))


if __name__ == "__main__":
    main()
