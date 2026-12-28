"""Strictly replay the paired Heat/ReLU physics-loss diagnostic."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from ganar_lw_independent.run_one import build_model


EXPERIMENT = "ABOK_Q1_RELU_PHYSICS_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(workspace: Path, config_path: Path, runs: Path,
           output: Path, table: Path) -> dict:
    workspace, config_path, runs, output, table = (path.resolve() for path in
                                                   (workspace, config_path, runs,
                                                    output, table))
    config = json.loads(config_path.read_text())
    summary_path = runs / EXPERIMENT / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "PASS_RELU_PHYSICS_FACTORIAL_DIAGNOSTIC" or
            summary["jobs"] != 6 or summary["failures"] or
            summary["config_sha256"] != sha(config_path) or
            summary["test_used_for_selection"] or
            summary["historical_command_proven"]):
        raise ValueError("paired ReLU physical-loss matrix is incomplete")
    release = workspace / config["source_release"]
    data = load_independent_dataset("nonlinear_heat_fem", release)
    dataset_path = release / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    geometry_path = release / "data_store/geometry/nonlinear_heat_fem/geometry.npz"
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    x_val = torch.as_tensor(data.x[data.validation_outer], dtype=torch.float32)
    y_val = torch.as_tensor(data.y[data.validation_outer], dtype=torch.float32)
    q_val = torch.as_tensor(raw["q"][data.validation_outer], dtype=torch.float32)
    x_test = torch.as_tensor(data.x[data.test], dtype=torch.float64)
    y_test = np.asarray(data.y[data.test])
    q_test = raw["q"][data.test]
    val_residual = HeatFEMTorchResidual(raw["z_mean"], raw["z_scale"])
    physical = make_system("nonlinear_heat_fem")
    rows = []
    for weight in config["physics_weights"]:
        branch = "weight_0" if weight == 0 else "weight_10"
        for seed in config["seeds"]:
            run_root = runs / EXPERIMENT / branch / str(seed)
            run_dir = run_root / "results/nonlinear_heat_fem/ganar_relu" / str(seed)
            metrics_path = run_dir / "metrics.json"
            checkpoint_path = run_dir / "checkpoint.pt"
            lock_path = run_root / "source_lock.json"
            metrics = json.loads(metrics_path.read_text())
            lock = json.loads(lock_path.read_text())
            if (metrics["system"] != "nonlinear_heat_fem" or
                    metrics["model"] != "ganar_relu" or metrics["seed"] != seed or
                    metrics["data_manifest"]["dataset_sha256"] != sha(dataset_path) or
                    metrics["data_manifest"]["geometry_sha256"] != sha(geometry_path) or
                    lock["config_sha256"] != sha(config_path) or
                    lock["physics_weight"] != weight or
                    lock["initialization_seed"] != 20261109 + seed or
                    lock["checkpoint_sha256"] != sha(checkpoint_path) or
                    lock["metrics_sha256"] != sha(metrics_path) or
                    lock["test_used_for_selection"]):
                raise ValueError(f"ReLU diagnostic artifact differs: {branch}/{seed}")
            model = build_model("ganar_relu", data, anchor_features=False)
            model.anchor_only = True
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
            model.load_state_dict(state, strict=True)
            model.float().eval()
            val_mse_terms, val_residual_terms = [], []
            with torch.no_grad():
                for start in range(0, len(x_val), 256):
                    stop = start + 256
                    prediction = model(x_val[start:stop])
                    val_mse_terms.append(float((prediction - y_val[start:stop]).square().mean()))
                    val_residual_terms.append(float(val_residual(
                        prediction, q_val[start:stop]).square().mean()))
            val_objective = (statistics.mean(val_mse_terms) +
                             weight * statistics.mean(val_residual_terms))
            if not np.isclose(val_objective, metrics["best_val"], rtol=1e-5, atol=1e-9):
                raise ValueError(f"ReLU validation objective does not replay: {branch}/{seed}")
            model.double().eval()
            with torch.no_grad():
                prediction_std = model(x_test).cpu().numpy()
            test_mse = float(np.mean((prediction_std - y_test) ** 2))
            if not np.isclose(test_mse, metrics["mse_std"], rtol=1e-9, atol=1e-12):
                raise ValueError(f"ReLU test MSE does not replay: {branch}/{seed}")
            state_physical = prediction_std * raw["z_scale"] + raw["z_mean"]
            residual = statistics.mean(
                float(np.linalg.norm(physical.residual(z, q)) /
                      math.sqrt(physical.state_dimension))
                for z, q in zip(state_physical, q_test))
            rows.append({"branch": branch, "seed": seed,
                         "physics_weight": weight,
                         "best_epoch": metrics["best_epoch"],
                         "replayed_val_objective": val_objective,
                         "saved_best_val": metrics["best_val"],
                         "replayed_test_mse": test_mse,
                         "physical_residual_mean": residual,
                         "training_wall_sec": metrics["wall_time"],
                         "checkpoint_sha256": sha(checkpoint_path),
                         "metrics_sha256": sha(metrics_path)})
    rows.sort(key=lambda r: (r["seed"], r["physics_weight"]))
    paired = []
    for seed in config["seeds"]:
        by_weight = {r["physics_weight"]: r for r in rows if r["seed"] == seed}
        paired.append({"seed": seed,
                       "weight10_minus_weight0_test_mse":
                           by_weight[10.0]["replayed_test_mse"] -
                           by_weight[0.0]["replayed_test_mse"],
                       "weight10_minus_weight0_residual":
                           by_weight[10.0]["physical_residual_mean"] -
                           by_weight[0.0]["physical_residual_mean"]})
    by_weight = {}
    for weight in config["physics_weights"]:
        members = [r for r in rows if r["physics_weight"] == weight]
        by_weight[str(int(weight))] = {
            "mean_test_mse": statistics.mean(r["replayed_test_mse"] for r in members),
            "sample_sd_test_mse": statistics.stdev(r["replayed_test_mse"] for r in members),
            "mean_physical_residual": statistics.mean(
                r["physical_residual_mean"] for r in members),
            "best_epochs": [r["best_epoch"] for r in members],
        }
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_RELU_PHYSICS_FACTORIAL_CHECKPOINT_REPLAY",
              "rows": rows, "paired_differences": paired,
              "by_weight": by_weight,
              "test_used_for_selection": False,
              "historical_command_proven": False,
              "paper_faithful_result": False,
              "source_sha256": {"config": sha(config_path),
                                "training_summary": sha(summary_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "table": sha(table), "code": sha(Path(__file__))},
              "scope": "Six new paired legacy-path Heat/ReLU runs varying only the explicit physical-residual weight at frozen model-construction seeds. These diagnose the historical selection discrepancy but do not recover its missing commands."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace, args.config, args.runs, args.out, args.table)
    print(json.dumps({"status": report["status"], "by_weight": report["by_weight"],
                      "paired_differences": report["paired_differences"]}, indent=2))


if __name__ == "__main__":
    main()
