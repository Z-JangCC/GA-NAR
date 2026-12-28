"""Independently replay the complete activation/GA-NAR holdout matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.evaluate_e06_ieee_activation_sweep_v5 import (
    ACTIVATIONS, HOLDOUT, LABELS, MODES, SUITE, VALIDATION,
    check_locks, model, source)
from rebuttal.run_e06_joint_operator import sha


def verify(evaluation: Path, output: Path, table: Path):
    raw, projector, validation = check_locks()
    summary_path = evaluation / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "E06_IEEE_ACTIVATION_V5_PHYSICAL_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["suite"] != sha(SUITE) or
            summary["source_hashes"]["holdout_lock"] != sha(HOLDOUT) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            summary["source_hashes"]["validation"] != sha(VALIDATION) or
            summary["validation_selected_original_activation"] !=
            validation["validation_selected_original_activation"] or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("activation summary or selection differs from prelock")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    rows = []
    for activation in ACTIVATIONS:
        for mode in MODES:
            for seed in (0, 1, 2):
                manifest, folder = source(activation, mode, seed)
                checkpoint = folder / "checkpoint.pt"
                metrics = json.loads((folder / "metrics.json").read_text())
                expected, = (row for row in summary["rows"]
                             if row["activation"] == activation and
                             row["mode"] == mode and row["seed"] == seed)
                if (metrics["manifest_sha256"] != sha(manifest) or
                        metrics["checkpoint_sha256"] != sha(checkpoint) or
                        expected["checkpoint_sha256"] != sha(checkpoint) or
                        metrics["test_or_holdout_used_for_selection"]):
                    raise ValueError(f"activation checkpoint differs: {activation}/{mode}/{seed}")
                network = model(activation, mode, seed, raw, projector)
                network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                                   weights_only=False)["state_dict"], strict=True)
                network.double().eval()
                vectors = evaluation / activation / mode / str(seed) / "vectors.npz"
                if expected["vectors_sha256"] != sha(vectors):
                    raise ValueError(f"activation vectors changed: {activation}/{mode}/{seed}")
                with np.load(vectors, allow_pickle=False) as saved:
                    prediction = saved["prediction_std"]
                    state = saved["physical_prediction"]
                    residual = saved["residual_per_sample"]
                if (prediction.shape != target.shape or state.shape != z.shape or
                        residual.shape != (len(q),)):
                    raise ValueError("activation prediction array has wrong shape")
                spots = [0, len(q) // 2, len(q) - 1]
                with torch.no_grad():
                    replay = network(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
                pred_error = float(np.max(np.abs(replay - prediction[spots])))
                transform_error = float(np.max(np.abs(state[:, retained] -
                                                      (prediction * raw["z_scale"] + raw["z_mean"]))))
                fixed_error = float(np.max(np.abs(state[:, removed] - fixed)))
                residual_error = max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                               math.sqrt(physical.state_dimension)) - residual[i])
                                     for i in spots)
                mse = float(np.mean((prediction - target) ** 2))
                residual_mean = float(residual.mean())
                if (pred_error > 2e-8 or transform_error > 1e-10 or
                        fixed_error > 1e-10 or residual_error > 1e-10 or
                        abs(mse - expected["standardized_mse"]) > 1e-12 or
                        abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
                    raise ValueError(f"activation replay failed: {activation}/{mode}/{seed}")
                rows.append({"activation": activation, "mode": mode, "seed": seed,
                             "standardized_mse": mse, "physical_residual_mean": residual_mean,
                             "trainable_parameters": expected["trainable_parameters"],
                             "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors),
                             "prediction_spot_max_abs_error": pred_error,
                             "residual_spot_max_abs_error": residual_error})
    if len(rows) != 36:
        raise ValueError("incomplete activation matrix")
    columns = ("activation", "mode", "seed", "standardized_mse", "physical_residual_mean",
               "trainable_parameters", "checkpoint_sha256", "vectors_sha256")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    report = {"status": "PASS_E06_IEEE_ACTIVATION_V5_HOLDOUT_REPLAY",
              "jobs": len(rows), "holdout_count": len(q),
              "max_prediction_spot_abs_error": max(row["prediction_spot_max_abs_error"] for row in rows),
              "max_residual_spot_abs_error": max(row["residual_spot_max_abs_error"] for row in rows),
              "validation_selected_original_activation":
                  validation["validation_selected_original_activation"],
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"suite": sha(SUITE), "validation": sha(VALIDATION),
                                "evaluation": sha(summary_path), "labels": sha(LABELS),
                                "table": sha(table), "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.evaluation.resolve(), args.out.resolve(), args.table.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "max_prediction_spot_abs_error")}, indent=2))


if __name__ == "__main__":
    main()
