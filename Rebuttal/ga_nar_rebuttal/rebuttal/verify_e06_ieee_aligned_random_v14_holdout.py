"""Independently replay physical and aligned-random IEEE holdout predictions."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from ganar.systems import make_system
from rebuttal.evaluate_e06_ieee_aligned_random_v14 import (
    HOLDOUT, LABELS, LOCK, MODES, PARENT, VALIDATION, source)
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, system_arrays

def verify(evaluation, output, table):
    summary_path = evaluation / "summary.json"
    summary = json.loads(summary_path.read_text())
    validation = json.loads(VALIDATION.read_text())
    if (summary["status"] != "E06_IEEE_ALIGNED_RANDOM_V14_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["manifest"] != sha(LOCK) or
            summary["source_hashes"]["parent"] != sha(PARENT) or
            summary["source_hashes"]["holdout"] != sha(HOLDOUT) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            summary["source_hashes"]["validation"] != sha(VALIDATION) or
            validation["status"] != "PASS_E06_IEEE_ALIGNED_RANDOM_V14_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("aligned random evidence chain differs")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    rows = []
    for seed in (0, 1, 2):
        for mode in MODES:
            manifest, folder = source(mode, seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            expected, = (row for row in summary["rows"] if row["mode"] == mode and row["seed"] == seed)
            if (metrics["manifest_sha256"] != sha(manifest) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    expected["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"checkpoint binding differs: {mode}/{seed}")
            vectors = evaluation / mode / str(seed) / "vectors.npz"
            if expected["vectors_sha256"] != sha(vectors):
                raise ValueError(f"vectors changed: {mode}/{seed}")
            with np.load(vectors, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("prediction vector shape differs")
            model = make_network("ieee118_acpf", "generic" if mode == "aligned_random" else mode,
                                 seed, raw, projector)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            spots = [0, len(q) // 2, len(q) - 1]
            with torch.no_grad():
                replay = model(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            pred_error = float(np.max(np.abs(replay - prediction[spots])))
            transform_error = float(np.max(np.abs(state[:, retained] -
                                                  (prediction * raw["z_scale"] + raw["z_mean"]))))
            fixed_error = float(np.max(np.abs(state[:, removed] - fixed)))
            res_error = max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                      math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)
            mse = float(np.mean((prediction - target) ** 2))
            residual_mean = float(residual.mean())
            if (pred_error > 2e-8 or transform_error > 1e-10 or fixed_error > 1e-10 or
                    res_error > 1e-10 or abs(mse - expected["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"holdout replay failed: {mode}/{seed}")
            rows.append({"seed": seed, "mode": mode, "standardized_mse": mse,
                         "physical_residual_mean": residual_mean,
                         "trainable_parameters": expected["trainable_parameters"],
                         "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors),
                         "prediction_spot_max_abs_error": pred_error,
                         "residual_spot_max_abs_error": res_error})
    if len(rows) != 9:
        raise ValueError("incomplete aligned random matrix")
    columns = ("seed", "mode", "standardized_mse", "physical_residual_mean",
               "trainable_parameters", "checkpoint_sha256", "vectors_sha256")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    report = {"status": "PASS_E06_IEEE_ALIGNED_RANDOM_V14_HOLDOUT_REPLAY",
              "jobs": len(rows), "holdout_count": len(q),
              "max_prediction_spot_abs_error": max(r["prediction_spot_max_abs_error"] for r in rows),
              "max_residual_spot_abs_error": max(r["residual_spot_max_abs_error"] for r in rows),
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(LOCK), "parent": sha(PARENT),
                                "holdout": sha(HOLDOUT), "evaluation": sha(summary_path),
                                "labels": sha(LABELS), "table": sha(table),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.evaluation.resolve(), args.out.resolve(), args.table.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "jobs", "max_prediction_spot_abs_error")}, indent=2))

if __name__ == "__main__":
    main()
