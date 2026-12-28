"""Independently replay V92 physics vectors and exact-uniform U allocation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def verify(workspace: Path, root: Path, summary_path: Path,
           output: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    holdout_path = root / "configs/lrkz_fair_controls_holdout_v92.json"
    holdout = json.loads(holdout_path.read_text())
    training_path = root / holdout["source_training_protocol"]
    training = json.loads(training_path.read_text())
    source = json.loads((root / training["source_training_data_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_FAIR_CONTROLS_HOLDOUT_V92"
    label_summary_path = label_root / "summary.json"
    if (summary["status"] != "LRKZ_V92_FAIR_PROJECTOR_EXACT_UNIFORM_NEW_HOLDOUT_COMPLETE" or
            summary["models"] != 63 or summary["settings"] != 7 or
            not summary["uniform_inference_exact"] or
            summary["model_selection_used_holdout"] or
            summary["source_hashes"]["config"] != sha(holdout_path) or
            summary["source_hashes"]["label_summary"] != sha(label_summary_path)):
        raise ValueError("V92 complete frozen evaluation invalid")
    checked = 0
    for system in training["systems"]:
        label_path = label_root / system / "labels.npz"
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            z_mean, z_scale = data["z_mean"], data["z_scale"]
            if system == "ieee118_acpf":
                retained = data["retained_output_indices"].astype(int)
                removed = data["removed_output_indices"].astype(int)
                fixed = data["fixed_output_values"]
        target = z[:, retained] if system == "ieee118_acpf" else z
        y = ((target - z_mean) / z_scale).astype(np.float32)
        physics = make_system(system)
        for row in (item for item in summary["rows"] if item["system"] == system):
            vector_path = (summary_path.parent / system / row["activation"] /
                           row["variant"] / str(row["seed"]) / "predictions.npz")
            model_folder = (root / "rebuttal_runs/LRKZ_FAIR_CONTROLS_TRAIN_V91" /
                            system / row["activation"] / row["variant"] / str(row["seed"]))
            if (row["labels_sha256"] != sha(label_path) or
                    row["prediction_vectors_sha256"] != sha(vector_path) or
                    row["checkpoint_sha256"] != sha(model_folder / "checkpoint.pt") or
                    row["training_metrics_sha256"] != sha(model_folder / "metrics.json")):
                raise ValueError(f"V92 model/vector provenance mismatch: {vector_path}")
            with np.load(vector_path, allow_pickle=False) as vectors:
                prediction = vectors["prediction_std"]
                physical = vectors["physical_prediction"]
                residual = vectors["physical_residuals"]
                pi = vectors["predicted_pi"]
            if (prediction.shape != y.shape or len(residual) != len(q) or
                    pi.shape != (len(q), 2) or not np.isfinite(pi).all() or
                    not np.allclose(pi.sum(-1), 1, atol=1e-12, rtol=0)):
                raise ValueError(f"V92 vector shape or allocation invalid: {vector_path}")
            reduced = prediction * z_scale + z_mean
            if system == "ieee118_acpf":
                if (not np.allclose(physical[:, retained], reduced, atol=1e-9, rtol=1e-9) or
                        not np.allclose(physical[:, removed], fixed, atol=1e-9, rtol=1e-9)):
                    raise ValueError(f"V92 IEEE reconstruction invalid: {vector_path}")
            elif not np.allclose(physical, reduced, atol=1e-9, rtol=1e-9):
                raise ValueError(f"V92 physical reconstruction invalid: {vector_path}")
            replay = np.asarray([
                np.linalg.norm(physics.residual(state, parameter)) /
                math.sqrt(physics.state_dimension)
                for state, parameter in zip(physical, q)])
            if (not np.allclose(replay, residual, atol=1e-10, rtol=1e-10) or
                    abs(float(residual.mean()) - row["residual_mean"]) > 1e-12 or
                    abs(float(np.quantile(residual, .95)) - row["residual_p95"]) > 1e-12 or
                    abs(float(np.mean((prediction - y)**2)) - row["mse_std"]) > 1e-12 or
                    abs(float(np.max(np.abs(pi - .5))) -
                        row["uniform_inference_max_abs_deviation"]) > 1e-12):
                raise ValueError(f"V92 metric replay failed: {vector_path}")
            if (row["variant"] == "allocation_uniform_exact" and
                    np.max(np.abs(pi - .5)) >
                    training["uniform_realized_allocation_tolerance"]):
                raise ValueError(f"V92 U is not uniformly allocated: {vector_path}")
            checked += 1
    if checked != 63:
        raise ValueError("V92 incomplete model vector matrix")
    result = {"status": "PASS_LRKZ_V92_63_FAIR_CONTROL_VECTOR_AND_UNIFORM_REPLAY",
              "models": checked, "settings": 7,
              "uniform_inference_exact": True,
              "source_hashes": {"evaluation": sha(summary_path),
                                "label_summary": sha(label_summary_path),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "summary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve(),
                    args.summary.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
