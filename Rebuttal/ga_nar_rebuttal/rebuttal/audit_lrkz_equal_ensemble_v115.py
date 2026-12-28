"""Development-only equal-seed ensemble diagnostic on V114 vectors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def audit(workspace: Path, root: Path) -> dict:
    source = json.loads((root / "configs/lrkz_equal_search_v65.json").read_text())
    cfg = json.loads((root / "configs/lrkz_four_activation_holdout_v114.json").read_text())
    vectors = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_EVAL_V114"
    labels_root = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_HOLDOUT_V114"
    variants = cfg["variants"]
    rows = []
    for system in cfg["systems"]:
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            norm = {key: data[key] for key in data.files}
        with np.load(labels_root / system / "labels.npz", allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        target = (z[:, norm["retained_output_indices"].astype(int)]
                  if system == "ieee118_acpf" else z)
        y = ((target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        physics = make_system(system)
        for activation in cfg["activations"]:
            metrics = {}
            for variant in variants:
                predictions = []
                for seed in cfg["seeds"]:
                    path = vectors / system / activation / variant / str(seed) / "predictions.npz"
                    with np.load(path, allow_pickle=False) as data:
                        predictions.append(data["prediction_std"])
                pred = np.mean(predictions, axis=0)
                physical = pred * norm["z_scale"] + norm["z_mean"]
                if system == "ieee118_acpf":
                    full = np.empty((len(q), int(norm["original_output_dimension"])))
                    full[:, norm["retained_output_indices"].astype(int)] = physical
                    full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
                    physical = full
                residual = np.asarray([
                    np.linalg.norm(physics.residual(state, parameter)) /
                    math.sqrt(physics.state_dimension)
                    for state, parameter in zip(physical, q)])
                metrics[variant] = {"mse": float(np.mean((pred - y) ** 2)),
                                    "residual": float(residual.mean())}
            p = metrics["physics_true"]
            gains = {variant: {key: 100 * (metrics[variant][key] - p[key]) /
                               metrics[variant][key] for key in ("mse", "residual")}
                     for variant in variants[1:]}
            rows.append({"system": system, "activation": activation,
                         "metrics": metrics, "p_gain_pct": gains})
    wins = {f"{key}_vs_{variant}": sum(
        row["metrics"]["physics_true"][key] < row["metrics"][variant][key]
        for row in rows)
        for key in ("mse", "residual") for variant in variants[1:]}
    min_gain = min(value for row in rows for result in row["p_gain_pct"].values()
                   for value in result.values())
    return {"status": "LRKZ_V115_DEVELOPMENT_ONLY_EQUAL_ENSEMBLE_V114_INPUTS",
            "rows": rows, "setting_wins": wins, "minimum_p_gain_pct": min_gain,
            "scope": "V114 test outcomes were already observed; this is only a development diagnostic and cannot replace a new untouched test."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"wins": result["setting_wins"],
                      "minimum_p_gain_pct": result["minimum_p_gain_pct"]}, indent=2))
    for row in result["rows"]:
        print(row["system"], row["activation"], row["p_gain_pct"])


if __name__ == "__main__":
    main()
