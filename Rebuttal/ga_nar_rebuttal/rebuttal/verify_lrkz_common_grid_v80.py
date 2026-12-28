"""Independently replay all V80 predictions and equation residuals."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.evaluate_lrkz_common_grid_v80 import source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def verify(workspace: Path, root: Path, summary_path: Path,
           output: Path) -> dict:
    report = json.loads(summary_path.read_text())
    config_path = root / "configs/lrkz_ten_system_common_grid_v80.json"
    config = json.loads(config_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_TEN_SYSTEM_HOLDOUT_V80"
    label_summary_path = label_root / "summary.json"
    if (report["status"] != "LRKZ_V80_TEN_SYSTEM_COMMON_GRID_HOLDOUT_COMPLETE" or
            report["systems"] != 10 or report["settings"] != 20 or
            report["models"] != 180 or
            report["activations"] != ["gelu", "softplus"] or
            report["model_selection_used_holdout"] or
            report["source_hashes"]["config"] != sha(config_path) or
            report["source_hashes"]["label_summary"] != sha(label_summary_path)):
        raise ValueError("V80 complete common-grid evaluation missing")
    checked = 0
    for system in config["systems"]:
        label_path = label_root / system / "labels.npz"
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        norm, _, _, _, _ = source_data(workspace, root, config, system)
        z_target = (z[:, norm["retained_output_indices"].astype(int)]
                    if system == "ieee118_acpf" else z)
        y = ((z_target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        physics = load_system(root, config, system)
        for row in (item for item in report["rows"] if item["system"] == system):
            vector_path = (summary_path.parent / system / row["activation"] /
                           row["variant"] / str(row["seed"]) / "predictions.npz")
            if (row["labels_sha256"] != sha(label_path) or
                    row["vector_sha256"] != sha(vector_path)):
                raise ValueError(f"V80 vector provenance mismatch: {vector_path}")
            with np.load(vector_path, allow_pickle=False) as data:
                prediction, physical, residual = (data[key] for key in
                                                  ("prediction_std", "physical_prediction",
                                                   "physical_residuals"))
            if (prediction.shape != y.shape or
                    physical.shape != (len(q), physics.state_dimension) or
                    residual.shape != (len(q),) or
                    not np.isfinite(prediction).all() or
                    not np.isfinite(residual).all()):
                raise ValueError(f"V80 vector shape/value mismatch: {vector_path}")
            reconstructed = prediction * norm["z_scale"] + norm["z_mean"]
            if system == "ieee118_acpf":
                retained = norm["retained_output_indices"].astype(int)
                removed = norm["removed_output_indices"].astype(int)
                if (not np.allclose(physical[:, retained], reconstructed,
                                    atol=1e-9, rtol=1e-9) or
                        not np.allclose(physical[:, removed], norm["fixed_output_values"],
                                        atol=1e-9, rtol=1e-9)):
                    raise ValueError(f"V80 IEEE reconstruction mismatch: {vector_path}")
            elif not np.allclose(physical, reconstructed, atol=1e-9, rtol=1e-9):
                raise ValueError(f"V80 physical reconstruction mismatch: {vector_path}")
            replay = np.asarray([
                np.linalg.norm(physics.residual(state, parameter)) /
                math.sqrt(physics.state_dimension)
                for state, parameter in zip(physical, q)])
            if (not np.allclose(replay, residual, atol=1e-10, rtol=1e-10) or
                    abs(float(residual.mean()) - row["residual_mean"]) > 1e-12 or
                    abs(float(np.mean((prediction - y) ** 2)) - row["mse_std"]) > 1e-12):
                raise ValueError(f"V80 physics/MSE replay mismatch: {vector_path}")
            checked += 1
    if checked != 180:
        raise ValueError("V80 vector matrix incomplete")
    result = {"status": "PASS_LRKZ_V80_180_MODEL_VECTOR_AND_EQUATION_REPLAY",
              "systems": 10, "settings": 20, "models": checked,
              "source_hashes": {"evaluation": sha(summary_path),
                                "labels": sha(label_summary_path),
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
    print(json.dumps({key: result[key] for key in
                      ("status", "systems", "models")}, indent=2))


if __name__ == "__main__":
    main()
