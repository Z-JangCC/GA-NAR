"""Replay all submitted Table 3 checkpoints with the training architecture."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    from ganar_lw_independent.data import load_independent_dataset
    from ganar_lw_independent.run_one import build_model
    from ganar_lw_independent.physics_satisfaction import (
        _heat_residual, _kuramoto_residual, _powerflow_residual,
    )

    residual_functions = {
        "ieee118_acpf": _powerflow_residual,
        "kuramoto64": _kuramoto_residual,
        "nonlinear_heat_fem": _heat_residual,
    }
    source_rows = json.loads((root / "ganar_lw_independent/results/physics_satisfaction.json").read_text())
    source_residual = {(r["system"], r["model"], r["seed"]): r for r in source_rows}
    code_sha = sha(Path(__file__).resolve())
    physics_sha = sha(root / "ganar_lw_independent/physics_satisfaction.py")
    summary = []
    for system in SYSTEMS:
        data = load_independent_dataset(system, root)
        data_sha = data.manifest["dataset_sha256"]
        raw = np.load(root / "data_store/processed" / system / "dataset.npz")
        q_test = raw["q"][data.test]
        z_mean, z_scale = raw["z_mean"], raw["z_scale"]
        x_test = torch.as_tensor(data.x[data.test], dtype=torch.float64)
        y_test = data.y[data.test]
        for activation in ACTIVATIONS:
            for prefix, variant in (("pm", "legacy_baseline"), ("ganar", "legacy_ganar")):
                name = f"{prefix}_{activation}"
                for seed in range(3):
                    run_dir = out / "E01" / system / activation / variant / str(seed)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    source_dir = root / "ganar_lw_independent/results" / system / name / str(seed)
                    checkpoint = source_dir / "checkpoint.pt"
                    checkpoint_sha = sha(checkpoint)
                    model = build_model(name, data, anchor_features=False)
                    if prefix == "ganar":
                        model.anchor_only = True
                    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
                    model.load_state_dict(state, strict=True)
                    model = model.double().eval()
                    with torch.no_grad():
                        prediction = model(x_test).cpu().numpy()
                    mse = float(np.mean((prediction - y_test) ** 2))
                    z_prediction = prediction * z_scale + z_mean
                    residuals = np.asarray([residual_functions[system](zz, qq)
                                            for zz, qq in zip(z_prediction, q_test)])
                    norms = np.linalg.norm(residuals, axis=1) / np.sqrt(residuals.shape[1])
                    residual_mean = float(norms.mean())
                    residual_rms = float(np.sqrt(np.mean(residuals ** 2)))
                    saved_metrics = json.loads((source_dir / "metrics.json").read_text())
                    historical = source_residual[(system, name, seed)]
                    if not np.isclose(mse, saved_metrics["mse_std"], rtol=1e-10, atol=1e-15):
                        raise ValueError(f"checkpoint MSE mismatch: {checkpoint}")
                    vectors = run_dir / "predictions_test.npz"
                    np.savez_compressed(vectors, prediction_std=prediction,
                                        residual_raw=residuals, test_index=data.test)
                    row = {
                        "experiment_id": "E01", "protocol_id": "LEGACY_MAIN_RIDGE",
                        "system": system, "activation": activation, "variant": variant,
                        "seed": seed, "checkpoint_path": str(checkpoint),
                        "checkpoint_sha256": checkpoint_sha, "dataset_sha256": data_sha,
                        "prediction_sha256": array_sha(prediction),
                        "residual_sha256": array_sha(residuals),
                        "replayed_mse_std": mse, "historical_mse_std": saved_metrics["mse_std"],
                        "replayed_residual_norm_mean": residual_mean,
                        "replayed_residual_rms": residual_rms,
                        "historical_residual_norm_mean": historical["residual_norm_mean"],
                        "historical_residual_rms": historical["residual_rms"],
                        "residual_relative_error": abs(residual_mean - historical["residual_norm_mean"]) /
                                                   max(abs(historical["residual_norm_mean"]), 1e-30),
                        "status": "REPLAYED_MSE_AND_RESIDUAL",
                    }
                    write_json(run_dir / "metrics.json", row)
                    write_json(run_dir / "artifact_manifest.json", {
                        "dataset_sha256": data_sha, "checkpoint_sha256": checkpoint_sha,
                        "replay_code_sha256": code_sha, "physics_code_sha256": physics_sha,
                        "vectors_sha256": sha(vectors), "prediction_sha256": row["prediction_sha256"],
                        "residual_sha256": row["residual_sha256"],
                    })
                    summary.append(row)
                    print(f"{system}/{activation}/{variant}/{seed}: residual relative error="
                          f"{row['residual_relative_error']:.4g}", flush=True)
    summary_path = out / "E01/replayed_main_table.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
