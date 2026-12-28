"""Verify the full paired auxiliary x physics Heat/ReLU diagnostic."""

from __future__ import annotations

import argparse
import csv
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
from rebuttal.run_abok_q1_relu_physics import sha


EXPERIMENT = "ABOK_Q1_RELU_AUX_PHYSICS_V2"


def verify(workspace: Path, config_path: Path, runs: Path,
           output: Path, table: Path) -> dict:
    workspace, config_path, runs, output, table = (path.resolve() for path in
                                                   (workspace, config_path, runs,
                                                    output, table))
    config = json.loads(config_path.read_text())
    summary_path = runs / EXPERIMENT / "summary.json"
    summary = json.loads(summary_path.read_text())
    previous_path = (workspace / "Rebuttal/ga_nar_rebuttal" /
                     config["base_no_aux_matrix"])
    previous = json.loads(previous_path.read_text())
    old_verify_path = (workspace / "Rebuttal/ga_nar_rebuttal/audits/"
                       "abok_q1_relu_physics_v1_verification.json")
    old_verify = json.loads(old_verify_path.read_text())
    if (summary["status"] != "PASS_RELU_AUX_PHYSICS_FACTORIAL" or
            summary["jobs"] != 6 or summary["failures"] or
            summary["config_sha256"] != sha(config_path) or
            summary["base_matrix_sha256"] != sha(previous_path) or
            summary["test_used_for_selection"] or
            old_verify["status"] != "PASS_RELU_PHYSICS_FACTORIAL_CHECKPOINT_REPLAY" or
            len(old_verify["rows"]) != 6):
        raise ValueError("complete paired ReLU diagnostic sources are missing")
    release = workspace / config["source_release"]
    data = load_independent_dataset("nonlinear_heat_fem", release)
    dataset_path = release / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    x_val = torch.as_tensor(data.x[data.validation_outer], dtype=torch.float32)
    y_val = torch.as_tensor(data.y[data.validation_outer], dtype=torch.float32)
    q_val = torch.as_tensor(raw["q"][data.validation_outer], dtype=torch.float32)
    x_test = torch.as_tensor(data.x[data.test], dtype=torch.float64)
    y_test = np.asarray(data.y[data.test])
    q_test = raw["q"][data.test]
    heat = HeatFEMTorchResidual(raw["z_mean"], raw["z_scale"])
    physics = make_system("nonlinear_heat_fem")
    rows = list(old_verify["rows"])
    for weight in config["physics_weights"]:
        branch = "aux_0p5_weight_0" if weight == 0 else "aux_0p5_weight_10"
        for seed in config["seeds"]:
            run_root = runs / EXPERIMENT / branch / str(seed)
            run_dir = run_root / "results/nonlinear_heat_fem/ganar_relu" / str(seed)
            metrics_path = run_dir / "metrics.json"
            checkpoint_path = run_dir / "checkpoint.pt"
            lock = json.loads((run_root / "source_lock.json").read_text())
            metrics = json.loads(metrics_path.read_text())
            if (lock["config_sha256"] != sha(config_path) or
                    lock["base_matrix_sha256"] != sha(previous_path) or
                    lock["physics_weight"] != weight or
                    lock["rho_loss_weight"] != 0.5 or
                    lock["pi_loss_weight"] != 0.5 or
                    lock["initialization_seed"] != 20261109 + seed or
                    lock["checkpoint_sha256"] != sha(checkpoint_path) or
                    lock["metrics_sha256"] != sha(metrics_path) or
                    metrics["seed"] != seed or metrics["model"] != "ganar_relu" or
                    metrics["data_manifest"]["dataset_sha256"] != sha(dataset_path) or
                    lock["test_used_for_selection"]):
                raise ValueError(f"auxiliary ReLU source lock differs: {branch}/{seed}")
            model = build_model("ganar_relu", data, anchor_features=False)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint_path, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.float().eval()
            mse_terms, residual_terms = [], []
            with torch.no_grad():
                for start in range(0, len(x_val), 256):
                    stop = start + 256
                    pred = model(x_val[start:stop])
                    mse_terms.append(float((pred - y_val[start:stop]).square().mean()))
                    residual_terms.append(float(heat(pred, q_val[start:stop]).square().mean()))
            val_objective = statistics.mean(mse_terms) + weight * statistics.mean(residual_terms)
            if not np.isclose(val_objective, metrics["best_val"], rtol=1e-5, atol=1e-9):
                raise ValueError(f"auxiliary ReLU validation score differs: {branch}/{seed}")
            model.double().eval()
            with torch.no_grad():
                prediction = model(x_test).cpu().numpy()
            mse = float(np.mean((prediction - y_test) ** 2))
            if not np.isclose(mse, metrics["mse_std"], rtol=1e-9, atol=1e-12):
                raise ValueError(f"auxiliary ReLU test MSE differs: {branch}/{seed}")
            physical_z = prediction * raw["z_scale"] + raw["z_mean"]
            residual = statistics.mean(float(np.linalg.norm(physics.residual(z, q)) /
                                             math.sqrt(physics.state_dimension))
                                       for z, q in zip(physical_z, q_test))
            rows.append({"branch": branch, "seed": seed,
                         "physics_weight": weight,
                         "auxiliary_weight": 0.5,
                         "best_epoch": metrics["best_epoch"],
                         "replayed_val_objective": val_objective,
                         "saved_best_val": metrics["best_val"],
                         "replayed_test_mse": mse,
                         "physical_residual_mean": residual,
                         "training_wall_sec": metrics["wall_time"],
                         "checkpoint_sha256": sha(checkpoint_path),
                         "metrics_sha256": sha(metrics_path)})
    for row in rows:
        row.setdefault("auxiliary_weight", 0.0)
    rows.sort(key=lambda r: (r["auxiliary_weight"], r["physics_weight"], r["seed"]))
    if len(rows) != 12:
        raise ValueError("full ReLU factorial has missing rows")
    by_cell = []
    for auxiliary in (0.0, 0.5):
        for weight in (0.0, 10.0):
            selected = [r for r in rows if r["auxiliary_weight"] == auxiliary and
                        r["physics_weight"] == weight]
            by_cell.append({"auxiliary_weight": auxiliary,
                            "physics_weight": weight,
                            "mean_test_mse": statistics.mean(r["replayed_test_mse"] for r in selected),
                            "sample_sd_test_mse": statistics.stdev(r["replayed_test_mse"] for r in selected),
                            "mean_physical_residual": statistics.mean(
                                r["physical_residual_mean"] for r in selected),
                            "best_epochs": [r["best_epoch"] for r in selected],
                            "checkpoint_hashes": [r["checkpoint_sha256"] for r in selected]})
    paired = []
    for seed in config["seeds"]:
        selected = {(r["auxiliary_weight"], r["physics_weight"]): r
                    for r in rows if r["seed"] == seed}
        paired.append({
            "seed": seed,
            "aux05_minus_aux0_at_physics0_mse": (
                selected[(0.5, 0.0)]["replayed_test_mse"] -
                selected[(0.0, 0.0)]["replayed_test_mse"]),
            "physics10_minus_0_at_aux0_mse": (
                selected[(0.0, 10.0)]["replayed_test_mse"] -
                selected[(0.0, 0.0)]["replayed_test_mse"]),
            "aux05_physics0_and_10_same_checkpoint": (
                selected[(0.5, 0.0)]["checkpoint_sha256"] ==
                selected[(0.5, 10.0)]["checkpoint_sha256"]),
        })
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_TWELVE_RELU_AUX_PHYSICS_CHECKPOINT_REPLAYS",
              "rows": rows, "by_cell": by_cell, "paired_differences": paired,
              "source_sha256": {"config": sha(config_path),
                                "new_training_summary": sha(summary_path),
                                "old_training_summary": sha(previous_path),
                                "old_replay": sha(old_verify_path),
                                "dataset": sha(dataset_path),
                                "table": sha(table), "code": sha(Path(__file__))},
              "historical_command_proven": False,
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "scope": "All 2x2x3 new Heat/ReLU checkpoints replay with paired initialization and frozen supervised splits. This isolates the effects of auxiliary supervision and physical residual weighting in the released legacy runner, but does not recover historical commands."}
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
    print(json.dumps({"status": report["status"], "by_cell": report["by_cell"],
                      "paired_differences": report["paired_differences"]}, indent=2))


if __name__ == "__main__":
    main()
