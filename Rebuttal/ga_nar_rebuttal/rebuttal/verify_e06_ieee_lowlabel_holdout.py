"""Independently replay all low-label operator checkpoints and physical vectors."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, system_arrays


def verify(manifest_path: Path, training: Path, evaluation: Path,
           validation_audit: Path, output: Path, table: Path):
    manifest = json.loads(manifest_path.read_text())
    summary_path = evaluation / "summary.json"
    summary = json.loads(summary_path.read_text())
    validation = json.loads(validation_audit.read_text())
    holdout = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_HOLDOUT_V1/labels.npz"
    quality_path = holdout.with_name("label_quality.json")
    if (summary["status"] != "E06_IEEE_LOWLABEL_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["training_manifest"] != sha(manifest_path) or
            summary["source_hashes"]["labels"] != sha(holdout) or
            validation["status"] != "PASS_E06_IEEE_LOWLABEL_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            validation["source_hashes"]["manifest"] != sha(manifest_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("low-label training/holdout evidence chain differs")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(holdout, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    results = []
    for seed in manifest["config"]["seeds"]:
        for mode in manifest["config"]["modes"]:
            folder = training / mode / str(seed)
            metrics_path = folder / "metrics.json"
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads(metrics_path.read_text())
            expected, = (row for row in summary["rows"]
                         if row["seed"] == seed and row["mode"] == mode)
            if (metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    expected["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError("checkpoint metadata differs from prelock")
            network = make_network("ieee118_acpf", mode, seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                               weights_only=False)["state_dict"], strict=True)
            network.double().eval()
            vector_path = evaluation / mode / str(seed) / "vectors.npz"
            if expected["vectors_sha256"] != sha(vector_path):
                raise ValueError("stored holdout vectors changed")
            with np.load(vector_path, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("holdout prediction array has the wrong shape")
            spots = (0, len(q) // 2, len(q) - 1)
            with torch.no_grad():
                replay = network(torch.as_tensor(x[list(spots)], dtype=torch.float64)).numpy()
            prediction_error = float(np.max(np.abs(replay - prediction[list(spots)])))
            transform_error = float(np.max(np.abs(state[:, retained] -
                                                  (prediction * raw["z_scale"] + raw["z_mean"]))))
            fixed_error = float(np.max(np.abs(state[:, removed] - fixed)))
            residual_error = max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                           math.sqrt(physical.state_dimension)) - residual[i])
                                 for i in spots)
            mse = float(np.mean((prediction - target) ** 2))
            residual_mean = float(np.mean(residual))
            if (prediction_error > 2e-8 or transform_error > 1e-10 or fixed_error > 1e-10 or
                    residual_error > 1e-10 or abs(mse - expected["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"low-label replay failed: {mode}/{seed}")
            results.append({"mode": mode, "seed": seed,
                            "standardized_mse": mse,
                            "physical_residual_mean": residual_mean,
                            "trainable_parameters": expected["trainable_parameters"],
                            "prediction_spot_max_abs_error": prediction_error,
                            "residual_spot_max_abs_error": residual_error,
                            "checkpoint_sha256": sha(checkpoint),
                            "vectors_sha256": sha(vector_path)})
    if len(results) != 9:
        raise ValueError("low-label paired matrix is incomplete")
    paired = []
    for seed in manifest["config"]["seeds"]:
        rows = {r["mode"]: r for r in results if r["seed"] == seed}
        paired.append({"seed": seed,
                       "physics_minus_generic_mse": rows["physics"]["standardized_mse"] - rows["generic"]["standardized_mse"],
                       "physics_minus_generic_residual": rows["physics"]["physical_residual_mean"] - rows["generic"]["physical_residual_mean"],
                       "physics_minus_original_mse": rows["physics"]["standardized_mse"] - rows["original"]["standardized_mse"]})
    table.parent.mkdir(parents=True, exist_ok=True)
    columns = ("seed", "mode", "standardized_mse", "physical_residual_mean",
               "trainable_parameters", "checkpoint_sha256", "vectors_sha256")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: r[key] for key in columns} for r in results)
    report = {"status": "PASS_E06_IEEE_LOWLABEL_HOLDOUT_REPLAY",
              "training_protocol": manifest["status"],
              "jobs": len(results), "holdout_count": len(q),
              "paired": paired,
              "physics_mse_wins_vs_generic": sum(r["physics_minus_generic_mse"] < 0 for r in paired),
              "physics_residual_wins_vs_generic": sum(r["physics_minus_generic_residual"] < 0 for r in paired),
              "max_prediction_spot_abs_error": max(r["prediction_spot_max_abs_error"] for r in results),
              "max_residual_spot_abs_error": max(r["residual_spot_max_abs_error"] for r in results),
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"manifest": sha(manifest_path),
                                "validation_audit": sha(validation_audit),
                                "evaluation": sha(summary_path),
                                "holdout": sha(holdout),
                                "label_quality": sha(quality_path),
                                "per_seed_table": sha(table),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--validation-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.manifest.resolve(), args.training.resolve(), args.evaluation.resolve(),
                    args.validation_audit.resolve(), args.out.resolve(), args.table.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "training_protocol", "jobs",
                       "physics_mse_wins_vs_generic")}, indent=2))


if __name__ == "__main__":
    main()
