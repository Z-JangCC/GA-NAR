"""Validate all saved H7 prediction/residual vectors against source data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rebuttal.replay_main_table import array_sha, sha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    runs = args.runs.resolve()
    with (runs / "E01_H7/replayed_h7_table.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 84 or len({(r["system"], r["activation"], r["model"], r["seed"])
                                   for r in rows}) != 84:
        raise ValueError("H7 replay does not contain 84 distinct runs")
    datasets = {}
    for system in {row["system"] for row in rows}:
        path = source / "data_store/processed" / system / "dataset.npz"
        with np.load(path) as raw:
            datasets[system] = {"test": raw["test"].astype(int),
                                "target": (raw["z"] - raw["z_mean"]) / raw["z_scale"],
                                "sha": sha(path)}
    max_mse_error = 0.0
    max_residual_error = 0.0
    for row in rows:
        system = row["system"]
        prefix = row["model"][:-len(row["activation"]) - 1]
        folder = runs / "E01_H7" / system / row["activation"] / prefix / row["seed"]
        vectors = folder / "predictions_test.npz"
        artifact = json.loads((folder / "artifact_manifest.json").read_text())
        if sha(vectors) != artifact["vectors_sha256"]:
            raise ValueError(f"vector artifact hash mismatch: {vectors}")
        if datasets[system]["sha"] != row["dataset_sha256"]:
            raise ValueError(f"dataset hash mismatch: {system}")
        if sha(Path(row["checkpoint_path"])) != row["checkpoint_sha256"]:
            raise ValueError(f"checkpoint hash mismatch: {row['checkpoint_path']}")
        with np.load(vectors) as data:
            ids = data["test_index"]
            prediction = data["prediction_std"]
            residual = data["residual_raw"]
        if not np.array_equal(ids, datasets[system]["test"]):
            raise ValueError(f"test split mismatch: {vectors}")
        if array_sha(prediction) != row["prediction_sha256"] or array_sha(residual) != row["residual_sha256"]:
            raise ValueError(f"prediction or residual hash mismatch: {vectors}")
        mse = float(np.mean((prediction - datasets[system]["target"][ids]) ** 2))
        residual_mean = float(np.mean(np.linalg.norm(residual, axis=1) /
                                      np.sqrt(residual.shape[1])))
        max_mse_error = max(max_mse_error, abs(mse - float(row["replayed_mse_std"])))
        max_residual_error = max(max_residual_error,
                                 abs(residual_mean - float(row["replayed_residual_norm_mean"])))
    result = {"status": "PASS", "runs": len(rows),
              "max_mse_abs_error_from_vectors": max_mse_error,
              "max_residual_mean_abs_error_from_vectors": max_residual_error,
              "max_mse_relative_error_vs_archived_csv": max(float(r["mse_relative_error"]) for r in rows),
              "max_residual_relative_error_vs_archived_csv": max(float(r["residual_relative_error"]) for r in rows)}
    if max_mse_error > 1e-12 or max_residual_error > 1e-12:
        raise ValueError(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
