"""Recompute Table 3 from saved E01 prediction and residual arrays."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")
VARIANTS = ("legacy_baseline", "legacy_ganar")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    runs = args.runs.resolve()
    output = args.out.resolve()
    rows = []
    for system in SYSTEMS:
        dataset_path = root / "data_store/processed" / system / "dataset.npz"
        with np.load(dataset_path) as data:
            target = (data["z"] - data["z_mean"]) / data["z_scale"]
            expected_test = data["test"]
        for activation in ACTIVATIONS:
            by_variant = {}
            for variant in VARIANTS:
                per_seed = []
                for seed in range(3):
                    folder = runs / "E01" / system / activation / variant / str(seed)
                    metrics_path = folder / "metrics.json"
                    artifact_path = folder / "artifact_manifest.json"
                    vectors_path = folder / "predictions_test.npz"
                    metrics = json.loads(metrics_path.read_text())
                    artifact = json.loads(artifact_path.read_text())
                    if artifact["vectors_sha256"] != sha(vectors_path):
                        raise ValueError(f"vectors changed: {vectors_path}")
                    if artifact["dataset_sha256"] != sha(dataset_path):
                        raise ValueError(f"dataset changed: {dataset_path}")
                    with np.load(vectors_path) as vectors:
                        ids = vectors["test_index"]
                        prediction = vectors["prediction_std"]
                        residual = vectors["residual_raw"]
                    if not np.array_equal(ids, expected_test):
                        raise ValueError(f"test indices changed: {vectors_path}")
                    mse = float(np.mean((prediction - target[ids]) ** 2))
                    residual_mean = float(np.mean(np.linalg.norm(residual, axis=1) /
                                                  np.sqrt(residual.shape[1])))
                    if not np.isclose(mse, metrics["replayed_mse_std"], rtol=1e-12, atol=1e-15):
                        raise ValueError(f"MSE does not match vectors: {vectors_path}")
                    if not np.isclose(residual_mean, metrics["replayed_residual_norm_mean"],
                                      rtol=1e-12, atol=1e-15):
                        raise ValueError(f"residual does not match vectors: {vectors_path}")
                    per_seed.append({"seed": seed, "mse": mse, "residual": residual_mean,
                                     "historical_residual": metrics["historical_residual_norm_mean"]})
                by_variant[variant] = per_seed
            baseline, ganar = (by_variant[variant] for variant in VARIANTS)
            baseline_mse, baseline_mse_sd = mean_sd([r["mse"] for r in baseline])
            ganar_mse, ganar_mse_sd = mean_sd([r["mse"] for r in ganar])
            baseline_res, baseline_res_sd = mean_sd([r["residual"] for r in baseline])
            ganar_res, ganar_res_sd = mean_sd([r["residual"] for r in ganar])
            historical_ganar_res, _ = mean_sd([r["historical_residual"] for r in ganar])
            rows.append({
                "system": system, "activation": activation, "seeds": "0;1;2",
                "baseline_mse_mean": baseline_mse, "baseline_mse_sample_sd": baseline_mse_sd,
                "ganar_mse_mean": ganar_mse, "ganar_mse_sample_sd": ganar_mse_sd,
                "baseline_residual_mean": baseline_res,
                "baseline_residual_sample_sd": baseline_res_sd,
                "replayed_ganar_residual_mean": ganar_res,
                "replayed_ganar_residual_sample_sd": ganar_res_sd,
                "historical_ganar_residual_mean": historical_ganar_res,
                "ganar_residual_history_error": ganar_res - historical_ganar_res,
                "historical_residual_reduction": (baseline_res - historical_ganar_res) / baseline_res,
                "replayed_residual_reduction": (baseline_res - ganar_res) / baseline_res,
                "residual_trend_reversed": ((baseline_res - historical_ganar_res) *
                                            (baseline_res - ganar_res) < 0),
                "paired_mse_win_count": sum(g["mse"] < b["mse"] for b, g in zip(baseline, ganar)),
                "paired_residual_win_count": sum(g["residual"] < b["residual"]
                                                 for b, g in zip(baseline, ganar)),
                "evidence": "REPLAYED_FROM_SAVED_PREDICTION_AND_RESIDUAL_VECTORS",
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reversed_rows = [(r["system"], r["activation"]) for r in rows if r["residual_trend_reversed"]]
    print(json.dumps({"rows": len(rows), "residual_trend_reversals": reversed_rows,
                      "mse_win_cells": sum(r["paired_mse_win_count"] == 3 for r in rows),
                      "residual_win_cells": sum(r["paired_residual_win_count"] == 3 for r in rows)},
                     indent=2))


if __name__ == "__main__":
    main()
