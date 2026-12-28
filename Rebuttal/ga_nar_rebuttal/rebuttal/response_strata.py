"""E07 train-defined input-norm strata from saved Table 3 vectors."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")


def vectors(path: Path, expected_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        ids = data["test_index"]
        if not np.array_equal(ids, expected_ids):
            raise ValueError(f"test ID mismatch in {path}")
        return data["prediction_std"], data["residual_raw"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    runs = args.runs.resolve()
    rows = []
    for system in SYSTEMS:
        with np.load(source / "data_store/processed" / system / "dataset.npz") as data:
            q, z, train, test = data["q"], data["z"], data["train"], data["test"]
            target = (z[test] - data["z_mean"]) / data["z_scale"]
        threshold = float(np.quantile(np.linalg.norm(q[train], axis=1), 0.75))
        test_norm = np.linalg.norm(q[test], axis=1)
        groups = {"low": test_norm < threshold, "high": test_norm >= threshold}
        if not all(mask.any() for mask in groups.values()):
            raise ValueError(f"empty input-norm stratum: {system}")
        for activation in ACTIVATIONS:
            for seed in range(3):
                path = runs / "E01" / system / activation
                base_pred, base_residual = vectors(
                    path / "legacy_baseline" / str(seed) / "predictions_test.npz", test)
                ganr_pred, ganr_residual = vectors(
                    path / "legacy_ganar" / str(seed) / "predictions_test.npz", test)
                base_error = np.mean((base_pred - target) ** 2, axis=1)
                ganr_error = np.mean((ganr_pred - target) ** 2, axis=1)
                base_norm = np.linalg.norm(base_residual, axis=1) / np.sqrt(base_residual.shape[1])
                ganr_norm = np.linalg.norm(ganr_residual, axis=1) / np.sqrt(ganr_residual.shape[1])
                for stratum, mask in groups.items():
                    base_mse = float(np.mean(base_error[mask]))
                    ganr_mse = float(np.mean(ganr_error[mask]))
                    base_res = float(np.mean(base_norm[mask]))
                    ganr_res = float(np.mean(ganr_norm[mask]))
                    rows.append({"system": system, "activation": activation, "seed": seed,
                                 "stratum": stratum, "n_test": int(mask.sum()),
                                 "train_q_norm_q75": threshold,
                                 "threshold_source": "train_q_only_no_test_target_selection",
                                 "baseline_mse_std": base_mse, "legacy_ganar_mse_std": ganr_mse,
                                 "paired_mse_reduction": (base_mse - ganr_mse) / base_mse,
                                 "baseline_residual_norm_mean": base_res,
                                 "legacy_ganar_residual_norm_mean": ganr_res,
                                 "paired_residual_reduction": (base_res - ganr_res) / base_res,
                                 "evidence": "REPLAYED_TEST_VECTORS_TRAIN_DEFINED_STRATA"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {}
    for system in SYSTEMS:
        for stratum in ("low", "high"):
            subset = [row for row in rows if row["system"] == system and row["stratum"] == stratum]
            reductions = [row["paired_mse_reduction"] for row in subset]
            summary[f"{system}/{stratum}"] = {"cells_x_seeds": len(subset),
                                             "mse_reduction_median": statistics.median(reductions),
                                             "mse_seed_wins": sum(value > 0 for value in reductions),
                                             "residual_seed_wins": sum(row["paired_residual_reduction"] > 0
                                                                       for row in subset)}
    report = {"status": "RECOMPUTED", "rows": len(rows),
              "threshold_rule": "75th percentile of raw q norm on train indices per system",
              "summary": summary,
              "caveat": "Input norm is an operating-regime proxy, not a certified response-curvature label."}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
