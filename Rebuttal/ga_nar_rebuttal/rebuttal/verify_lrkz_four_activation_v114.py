"""Replay all 108 V114 prediction vectors against physical equations."""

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
    cfg_path = root / "configs/lrkz_four_activation_holdout_v114.json"
    cfg = json.loads(cfg_path.read_text())
    old = json.loads((root / cfg["source_original_training_protocol"]).read_text())
    source = json.loads((root / old["source_training_data_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_HOLDOUT_V114"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (report["status"] != "LRKZ_V114_FOUR_ACTIVATION_EXACT_U_NEW_HOLDOUT_COMPLETE" or
            report["models"] != 108 or report["settings"] != 12 or
            len(report["rows"]) != 108 or len(report["groups"]) != 12 or
            report["source_hashes"]["labels"] != sha(label_summary_path) or
            labels["models_frozen_before_labels"] != 108):
        raise ValueError("V114 evaluation or labels incomplete")
    frozen = {(r["system"], r["activation"], r["variant"], r["seed"]): r
              for r in labels["frozen_models"]}
    seen = []
    max_mse_error = 0.0
    max_residual_error = 0.0
    for system in cfg["systems"]:
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            norm = {key: data[key] for key in data.files}
        label_path = label_root / system / "labels.npz"
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        target = (z[:, norm["retained_output_indices"].astype(int)]
                  if system == "ieee118_acpf" else z)
        y = ((target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        physics = make_system(system)
        for row in (r for r in report["rows"] if r["system"] == system):
            key = row["system"], row["activation"], row["variant"], row["seed"]
            vector_path = (evaluation / row["system"] / row["activation"] /
                           row["variant"] / str(row["seed"]) / "predictions.npz")
            source_root = root / cfg["original_model_root" if row["source"] == "V99"
                                     else "completion_model_root"]
            model_folder = source_root / row["system"] / row["activation"] / row["variant"] / str(row["seed"])
            checkpoint_path = model_folder / "checkpoint.pt"
            metric_path = model_folder / "metrics.json"
            if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                    frozen[key]["checkpoint_sha256"] != sha(checkpoint_path) or
                    frozen[key]["metrics_sha256"] != sha(metric_path) or
                    row["labels_sha256"] != sha(label_path) or
                    row["predictions_sha256"] != sha(vector_path) or
                    row["stage_b_trainable_parameters"] !=
                    frozen[key]["stage_b_trainable_parameters"]):
                raise ValueError(f"V114 provenance mismatch: {key}")
            with np.load(vector_path, allow_pickle=False) as data:
                pred = data["prediction_std"]
                physical = data["physical_prediction"]
                stored_residual = data["physical_residuals"]
                pi = data["predicted_pi"]
            if pred.shape != y.shape or len(stored_residual) != len(q):
                raise ValueError(f"V114 prediction shape mismatch: {key}")
            mse = float(np.mean((pred - y) ** 2))
            residual = np.asarray([
                np.linalg.norm(physics.residual(state, parameter)) /
                math.sqrt(physics.state_dimension)
                for state, parameter in zip(physical, q)])
            mse_error = abs(mse - row["mse_std"])
            residual_error = max(abs(float(residual.mean()) - row["residual_mean"]),
                                 float(np.max(np.abs(residual - stored_residual))))
            max_mse_error = max(max_mse_error, mse_error)
            max_residual_error = max(max_residual_error, residual_error)
            if (mse_error > 1e-12 or residual_error > 1e-12 or
                    (row["variant"] == "allocation_uniform_exact" and
                     float(np.max(np.abs(pi - .5))) >
                     old["uniform_realized_allocation_tolerance"])):
                raise ValueError(f"V114 metric or exact-U replay failed: {key}")
            seen.append(key)
    if len(seen) != 108 or len(set(seen)) != 108:
        raise ValueError("V114 replay incomplete")
    return {"status": "PASS_LRKZ_V114_108_MODEL_VECTOR_PHYSICS_REPLAY",
            "models": 108, "settings": 12,
            "max_mse_replay_error": max_mse_error,
            "max_residual_replay_error": max_residual_error,
            "source_hashes": {"evaluation": sha(summary_path),
                              "labels": sha(label_summary_path),
                              "verifier": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "evaluation", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve(),
                    args.evaluation.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "models": result["models"]}))


if __name__ == "__main__":
    main()
