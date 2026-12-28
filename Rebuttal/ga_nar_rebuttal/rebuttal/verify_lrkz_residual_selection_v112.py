"""Independently replay V112 metrics from frozen prediction vectors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def verify(workspace: Path, root: Path, evaluation: Path) -> dict:
    summary_path = evaluation / "summary.json"
    report = json.loads(summary_path.read_text())
    if (report["status"] != "LRKZ_V112_MATCHED_RESIDUAL_SELECTION_NEW_HOLDOUT_COMPLETE" or
            report["models"] != 63 or report["settings"] != 7 or len(report["rows"]) != 63):
        raise ValueError("V112 summary incomplete")
    cfg = json.loads((root / "configs/lrkz_residual_selection_holdout_v112.json").read_text())
    training = json.loads((root / cfg["source_training_protocol"]).read_text())
    prior = json.loads((root / training["source_training_protocol"]).read_text())
    source = json.loads((root / prior["source_training_data_protocol"]).read_text())
    labels_root = root / "rebuttal_runs/LRKZ_RESIDUAL_SELECTION_HOLDOUT_V112"
    label_manifest = json.loads((labels_root / "summary.json").read_text())
    frozen = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in label_manifest["frozen_models"]}
    if label_manifest["models_frozen_before_labels"] != 63:
        raise ValueError("V112 labels preceded freeze")
    checked = []
    for system in cfg["systems"]:
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            norm = {key: data[key] for key in data.files}
        label_path = labels_root / system / "labels.npz"
        with np.load(label_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
        target = (z[:, norm["retained_output_indices"].astype(int)]
                  if system == "ieee118_acpf" else z)
        y = ((target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        physics = make_system(system)
        for row in (item for item in report["rows"] if item["system"] == system):
            key = row["system"], row["activation"], row["variant"], row["seed"]
            model_folder = (root / cfg["source_model_root"] /
                            row["system"] / row["activation"] / row["variant"] / str(row["seed"]))
            checkpoint_path = model_folder / "checkpoint.pt"
            metric_path = model_folder / "metrics.json"
            metric = json.loads(metric_path.read_text())
            vector_path = (evaluation / row["system"] / row["activation"] /
                           row["variant"] / str(row["seed"]) / "predictions.npz")
            if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                    frozen[key]["checkpoint_sha256"] != sha(checkpoint_path) or
                    frozen[key]["metrics_sha256"] != sha(metric_path) or
                    row["predictions_sha256"] != sha(vector_path) or
                    row["labels_sha256"] != sha(label_path) or
                    metric["selected_epoch"] != row["selected_epoch"] or
                    metric["epochs_completed"] != training["finetune_epochs"]):
                raise ValueError(f"V112 source hash or training mismatch: {key}")
            with np.load(vector_path, allow_pickle=False) as vectors:
                prediction = vectors["prediction_std"]
                physical = vectors["physical_prediction"]
                stored_residual = vectors["physical_residuals"]
                pi = vectors["predicted_pi"]
            if prediction.shape != y.shape or len(stored_residual) != len(q):
                raise ValueError(f"V112 prediction shape mismatch: {key}")
            mse = float(np.mean((prediction - y) ** 2))
            if abs(mse - row["mse_std"]) > 1e-12:
                raise ValueError(f"V112 MSE replay mismatch: {key}")
            residual = np.asarray([
                np.linalg.norm(physics.residual(state, parameter)) /
                math.sqrt(physics.state_dimension)
                for state, parameter in zip(physical, q)])
            if (np.max(np.abs(residual - stored_residual)) > 1e-12 or
                    abs(float(residual.mean()) - row["residual_mean"]) > 1e-12 or
                    (row["variant"] == "allocation_uniform_exact" and
                     np.max(np.abs(pi - .5)) >
                     prior["uniform_realized_allocation_tolerance"])):
                raise ValueError(f"V112 residual or uniform replay mismatch: {key}")
            checked.append(key)
    if len(checked) != 63 or len(set(checked)) != 63:
        raise ValueError("V112 replay did not cover all models")
    return {"status": "PASS_LRKZ_V112_63_MODEL_VECTOR_PHYSICS_REPLAY",
            "models": len(checked), "settings": 7,
            "source_hashes": {"evaluation": sha(summary_path),
                              "labels": sha(labels_root / "summary.json"),
                              "verifier": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "evaluation", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace.resolve(), args.root.resolve(),
                    args.evaluation.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "models": report["models"]}))


if __name__ == "__main__":
    main()
