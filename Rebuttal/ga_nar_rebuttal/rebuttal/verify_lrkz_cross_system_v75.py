"""Replay all V75 prediction and equation-residual vectors independently."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_cross_system_data_v74 import load_system, sha


def verify(root: Path, summary_path: Path, output: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    config_path = root / "configs/lrkz_cross_system_extension_v74.json"
    config = json.loads(config_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_HOLDOUT_V75"
    label_summary_path = label_root / "summary.json"
    audit_path = root / "audits/lrkz_cross_system_v74_training_verification.json"
    if (summary["status"] != "LRKZ_V75_FOUR_SYSTEM_THREE_ARM_FRESH_HOLDOUT_COMPLETE" or
            summary["models"] != 72 or summary["settings"] != 8 or
            summary["paired_rows"] != 48 or
            summary["model_selection_used_holdout"] or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["training_audit"] != sha(audit_path) or
            summary["source_hashes"]["label_summary"] != sha(label_summary_path)):
        raise ValueError("V75 complete evaluation missing or changed")
    model_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_TRAIN_V74"
    data_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_DATA_V74"
    checked = 0
    for system_name in config["systems"]:
        label_path = label_root / system_name / "labels.npz"
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        with np.load(data_root / system_name / "train_val.npz", allow_pickle=False) as data:
            z_mean, z_scale = data["z_mean"], data["z_scale"]
        y = ((z - z_mean) / z_scale).astype(np.float32)
        system = load_system(root, config, system_name)
        for row in (item for item in summary["rows"] if item["system"] == system_name):
            key = (system_name, row["activation"], row["variant"], str(row["seed"]))
            vector_path = summary_path.parent.joinpath(*key) / "predictions.npz"
            model_folder = model_root.joinpath(*key)
            checkpoint_path = model_folder / "checkpoint.pt"
            metrics_path = model_folder / "metrics.json"
            if (row["labels_sha256"] != sha(label_path) or
                    row["checkpoint_sha256"] != sha(checkpoint_path) or
                    row["training_metrics_sha256"] != sha(metrics_path) or
                    row["prediction_vectors_sha256"] != sha(vector_path)):
                raise ValueError(f"V75 source hash mismatch: {vector_path}")
            with np.load(vector_path, allow_pickle=False) as vectors:
                prediction = vectors["prediction_std"]
                physical = vectors["physical_prediction"]
                residual = vectors["physical_residuals"]
            if (prediction.shape != y.shape or physical.shape != z.shape or
                    residual.shape != (len(q),) or
                    not np.allclose(physical, prediction * z_scale + z_mean,
                                    atol=1e-10, rtol=1e-10)):
                raise ValueError(f"V75 reconstruction mismatch: {vector_path}")
            replay = np.asarray([
                np.linalg.norm(system.residual(state, parameter)) /
                math.sqrt(system.state_dimension)
                for state, parameter in zip(physical, q)])
            if (not np.allclose(replay, residual, atol=1e-12, rtol=1e-12) or
                    abs(float(residual.mean()) - row["residual_mean"]) > 1e-12 or
                    abs(float(np.mean((prediction - y) ** 2)) - row["mse_std"]) > 1e-12):
                raise ValueError(f"V75 equation/MSE replay failed: {vector_path}")
            checked += 1
    if checked != 72:
        raise ValueError("V75 missing vector rows")
    report = {"status": "PASS_LRKZ_V75_72_MODEL_VECTOR_AND_EQUATION_REPLAY",
              "models": checked, "systems": 4, "settings": 8,
              "source_hashes": {"evaluation": sha(summary_path),
                                "label_summary": sha(label_summary_path),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "summary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root.resolve(), args.summary.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
