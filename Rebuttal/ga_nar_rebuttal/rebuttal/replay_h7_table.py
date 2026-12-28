"""Read-only replay of the full 7 x 4 x 3 Appendix H release."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from rebuttal.replay_main_table import array_sha, sha, write_json


SETTINGS = {
    "ieee118_acpf": ("relu", "gelu", "swiglu"),
    "kuramoto64": ("relu", "gelu"),
    "nonlinear_heat_fem": ("relu", "softplus"),
}
METHODS = {"Original Baseline": "pm", "Capacity Control": "capacity",
           "Generic Geometry Control": "generic_geometry", "Full GA-NAR": "ganar"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    out = args.out.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))
    from ganar_lw_independent.physics_satisfaction import (
        _heat_residual, _kuramoto_residual, _model, _powerflow_residual,
    )

    residual_functions = {"ieee118_acpf": _powerflow_residual,
                          "kuramoto64": _kuramoto_residual,
                          "nonlinear_heat_fem": _heat_residual}
    csv_path = root / "ganar_lw_independent/results/final_ga_ablation_per_seed.csv"
    with csv_path.open(newline="") as stream:
        source = list(csv.DictReader(stream))
    lookup = {(r["system"], r["activation"], r["method"], int(r["seed"])): r for r in source}
    if len(source) != 84 or len(lookup) != 84:
        raise ValueError("H7 source matrix must have 84 unique rows")
    summary = []
    code_sha = sha(Path(__file__).resolve())
    physics_sha = sha(root / "ganar_lw_independent/physics_satisfaction.py")
    for system, activations in SETTINGS.items():
        dataset_path = root / "data_store/processed" / system / "dataset.npz"
        dataset_sha = sha(dataset_path)
        with np.load(dataset_path) as raw:
            q_all, z_all = raw["q"], raw["z"]
            z_mean, z_scale = raw["z_mean"], raw["z_scale"]
            test = raw["test"].astype(int)
            y_test = (z_all[test] - z_mean) / z_scale
            q_test = q_all[test]
        for activation in activations:
            for method, prefix in METHODS.items():
                model_name = f"{prefix}_{activation}"
                for seed in range(3):
                    data, model = _model(system, model_name, seed)
                    if not np.array_equal(data.test, test):
                        raise ValueError(f"test split changed: {system}")
                    x = torch.as_tensor(data.x[test], dtype=torch.float64)
                    with torch.no_grad():
                        prediction = model(x).cpu().numpy()
                    mse = float(np.mean((prediction - y_test) ** 2))
                    z_prediction = prediction * z_scale + z_mean
                    residuals = np.asarray([residual_functions[system](z, q)
                                            for z, q in zip(z_prediction, q_test)])
                    residual_norm_mean = float(np.mean(np.linalg.norm(residuals, axis=1) /
                                                       np.sqrt(residuals.shape[1])))
                    residual_rms = float(np.sqrt(np.mean(residuals ** 2)))
                    archived = lookup[(system, activation, method, seed)]
                    run_dir = out / "E01_H7" / system / activation / prefix / str(seed)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    vectors = run_dir / "predictions_test.npz"
                    np.savez_compressed(vectors, prediction_std=prediction,
                                        residual_raw=residuals, test_index=test)
                    checkpoint = root / "ganar_lw_independent/results" / system / model_name / str(seed) / "checkpoint.pt"
                    row = {"experiment_id": "E01_H7", "protocol_id": "LEGACY_H7_ANCHOR",
                           "system": system, "activation": activation, "method": method,
                           "model": model_name, "seed": seed,
                           "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha(checkpoint),
                           "dataset_sha256": dataset_sha,
                           "prediction_sha256": array_sha(prediction),
                           "residual_sha256": array_sha(residuals),
                           "replayed_mse_std": mse, "archived_mse_std": float(archived["mse_std"]),
                           "replayed_residual_norm_mean": residual_norm_mean,
                           "archived_residual_norm_mean": float(archived["residual_norm_mean"]),
                           "replayed_residual_rms": residual_rms,
                           "archived_residual_rms": float(archived["residual_rms"]),
                           "mse_relative_error": abs(mse - float(archived["mse_std"])) /
                                                 max(abs(float(archived["mse_std"])), 1e-30),
                           "residual_relative_error": abs(residual_norm_mean -
                                                          float(archived["residual_norm_mean"])) /
                                                      max(abs(float(archived["residual_norm_mean"])), 1e-30)}
                    write_json(run_dir / "metrics.json", row)
                    write_json(run_dir / "artifact_manifest.json", {
                        "dataset_sha256": dataset_sha, "checkpoint_sha256": row["checkpoint_sha256"],
                        "replay_code_sha256": code_sha, "physics_code_sha256": physics_sha,
                        "vectors_sha256": sha(vectors), "prediction_sha256": row["prediction_sha256"],
                        "residual_sha256": row["residual_sha256"]})
                    summary.append(row)
                    print(f"{system}/{activation}/{model_name}/{seed}: "
                          f"mse={row['mse_relative_error']:.3g}, "
                          f"residual={row['residual_relative_error']:.3g}", flush=True)
    summary_path = out / "E01_H7/replayed_h7_table.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    if len(summary) != 84:
        raise ValueError(f"incomplete H7 replay: {len(summary)}")
    print(json.dumps({"runs": len(summary),
                      "max_mse_relative_error": max(r["mse_relative_error"] for r in summary),
                      "max_residual_relative_error": max(r["residual_relative_error"] for r in summary)},
                     indent=2))


if __name__ == "__main__":
    main()
