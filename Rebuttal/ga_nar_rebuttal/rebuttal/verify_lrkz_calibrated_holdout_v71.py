"""Replay V71 metrics from archived predictions and physical labels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def verify(workspace: Path, root: Path, summary_path: Path, output: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    valid_statuses = {"LRKZ_V71_THREE_ARM_NEW_HOLDOUT_COMPLETE",
                      "LRKZ_V72_VALIDATION_CALIBRATED_NEW_HOLDOUT_COMPLETE"}
    if (summary["status"] not in valid_statuses or
            summary["models"] != 63 or summary["paired_rows"] != 42 or
            summary["model_selection_used_holdout"]):
        raise ValueError("V71 full evaluation incomplete")
    holdout_path = root / "configs/lrkz_calibrated_holdout_v71.json"
    holdout = json.loads(holdout_path.read_text())
    train_path = root / holdout["training_protocol"]
    train = json.loads(train_path.read_text())
    source = json.loads((root / train["source_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_CALIBRATED_HOLDOUT_V71"
    label_summary_path = label_root / "summary.json"
    label_summary = json.loads(label_summary_path.read_text())
    if (summary["source_hashes"]["config"] != sha(holdout_path) or
            summary["source_hashes"]["training_config"] != sha(train_path) or
            summary["source_hashes"]["label_summary"] != sha(label_summary_path)):
        raise ValueError("V71 evaluation source mismatch")
    selected_temperatures = {}
    if summary["validation_calibration_applied"]:
        selection_path = root / "rebuttal_runs/LRKZ_VALIDATION_CALIBRATION_V72/selection.json"
        if summary["source_hashes"]["calibration"] != sha(selection_path):
            raise ValueError("V72 calibration selection hash mismatch")
        selection = json.loads(selection_path.read_text())
        selected_temperatures = {row["key"]: row["selected_temperature"]
                                 for row in selection["choices"]}
    checked = 0
    for system, activations in train["systems"].items():
        label_path = label_root / system / "labels.npz"
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            z_mean, z_scale = data["z_mean"], data["z_scale"]
            retained = data["retained_output_indices"].astype(int) if system == "ieee118_acpf" else None
            removed = data["removed_output_indices"].astype(int) if system == "ieee118_acpf" else None
            fixed = data["fixed_output_values"] if system == "ieee118_acpf" else None
        z_target = z[:, retained] if system == "ieee118_acpf" else z
        y = ((z_target - z_mean) / z_scale).astype(np.float32)
        physics = make_system(system)
        rows = [row for row in summary["rows"] if row["system"] == system]
        for row in rows:
            if selected_temperatures:
                key = f"{system}/{row['activation']}/{row['variant']}/{row['seed']}"
                if abs(row["evaluation_temperature"] - selected_temperatures[key]) > 1e-12:
                    raise ValueError(f"V72 selected temperature mismatch: {key}")
            vector_path = (summary_path.parent / system / row["activation"] /
                           row["variant"] / str(row["seed"]) / "predictions.npz")
            metric_path = (root / holdout["training_root"] / system / row["activation"] /
                           row["variant"] / str(row["seed"]) / "metrics.json")
            checkpoint_path = metric_path.parent / "checkpoint.pt"
            if (row["labels_sha256"] != sha(label_path) or
                    row["training_metrics_sha256"] != sha(metric_path) or
                    row["checkpoint_sha256"] != sha(checkpoint_path) or
                    row["prediction_vectors_sha256"] != sha(vector_path)):
                raise ValueError(f"V71 provenance mismatch: {vector_path}")
            with np.load(vector_path, allow_pickle=False) as data:
                prediction = data["prediction_std"]
                physical = data["physical_prediction"]
                residual = data["physical_residuals"]
            if (prediction.shape != y.shape or len(residual) != len(q) or
                    not np.isfinite(prediction).all() or not np.isfinite(residual).all()):
                raise ValueError(f"V71 vector invalid: {vector_path}")
            expected_physical = prediction * z_scale + z_mean
            if system == "ieee118_acpf":
                if (not np.allclose(physical[:, retained], expected_physical, atol=1e-9, rtol=1e-9) or
                        not np.allclose(physical[:, removed], fixed, atol=1e-9, rtol=1e-9)):
                    raise ValueError(f"V71 IEEE reconstruction mismatch: {vector_path}")
            elif not np.allclose(physical, expected_physical, atol=1e-9, rtol=1e-9):
                raise ValueError(f"V71 physical reconstruction mismatch: {vector_path}")
            replay_residual = np.asarray([
                np.linalg.norm(physics.residual(state, parameter)) /
                math.sqrt(physics.state_dimension)
                for state, parameter in zip(physical, q)])
            if (not np.allclose(replay_residual, residual, atol=1e-10, rtol=1e-10) or
                    abs(float(residual.mean()) - row["residual_mean"]) > 1e-12 or
                    abs(float(np.mean((prediction - y) ** 2)) - row["mse_std"]) > 1e-12):
                raise ValueError(f"V71 metric replay mismatch: {vector_path}")
            checked += 1
    if checked != 63:
        raise ValueError("V71 missing archived model vectors")
    report = {"status": ("PASS_LRKZ_V72_63_CALIBRATED_VECTOR_AND_PHYSICS_REPLAY"
                         if summary["validation_calibration_applied"] else
                         "PASS_LRKZ_V71_63_MODEL_VECTOR_AND_PHYSICS_REPLAY"),
              "models": checked, "settings": 7, "source_hashes": {
                  "evaluation": sha(summary_path), "holdout_config": sha(holdout_path),
                  "label_summary": sha(label_summary_path), "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "summary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace.resolve(), args.root.resolve(),
                    args.summary.resolve(), args.out.resolve())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
