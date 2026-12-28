"""Independently replay V13 PINN predictions and physical residuals."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_independent_pinn_paired_v13 import MANIFEST, make_model

HOLDOUT = ROOT / "configs/gypj_e06_independent_pinn_paired_holdout_locked_v13.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_HOLDOUT_V13/labels.npz"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_V13"
EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_EVAL_V13"
VALIDATION = ROOT / "audits/gypj_independent_pinn_paired_v13_training_verification.json"

def verify(output, table):
    manifest = json.loads(MANIFEST.read_text())
    summary_path = EVALUATION / "summary.json"
    summary = json.loads(summary_path.read_text())
    validation = json.loads(VALIDATION.read_text())
    if (summary["status"] != "E06_GYPJ_PINN_V13_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["manifest"] != sha(MANIFEST) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            summary["source_hashes"]["validation"] != sha(VALIDATION) or
            validation["status"] != "PASS_GYPJ_PINN_V13_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("PINN V13 evidence chain differs")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    physical = make_system("ieee118_acpf")
    rows = []
    for seed in manifest["config"]["seeds"]:
        for mode in manifest["config"]["modes"]:
            folder = TRAINING / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            expected, = (row for row in summary["rows"] if row["mode"] == mode and row["seed"] == seed)
            if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                    expected["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(MANIFEST) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"PINN checkpoint changed: {mode}/{seed}")
            vectors = EVALUATION / mode / str(seed) / "vectors.npz"
            if expected["vectors_sha256"] != sha(vectors):
                raise ValueError(f"PINN vectors changed: {mode}/{seed}")
            with np.load(vectors, allow_pickle=False) as saved:
                stored = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            model = make_model(mode, seed, projector)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            spots = [0, len(q) // 2, len(q) - 1]
            with torch.no_grad():
                replay = model(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            prediction_error = float(np.max(np.abs(replay - stored[spots])))
            reconstruction_error = float(np.max(np.abs(state[:, retained] -
                                                      (stored * raw["z_scale"] + raw["z_mean"]))))
            fixed_error = float(np.max(np.abs(state[:, removed] - fixed)))
            residual_error = max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                           math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)
            mse = float(np.mean((stored - target) ** 2))
            residual_mean = float(residual.mean())
            if (prediction_error > 2e-8 or reconstruction_error > 1e-10 or
                    fixed_error > 1e-10 or residual_error > 1e-10 or
                    abs(mse - expected["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"PINN V13 holdout replay mismatch: {mode}/{seed}")
            rows.append({"seed": seed, "mode": mode, "standardized_mse": mse,
                         "physical_residual_mean": residual_mean,
                         "trainable_parameters": expected["trainable_parameters"],
                         "extra_residual_calls": expected["extra_residual_calls"],
                         "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors),
                         "prediction_spot_max_abs_error": prediction_error})
    if len(rows) != 9:
        raise ValueError("incomplete PINN V13 matrix")
    fields = ("seed", "mode", "standardized_mse", "physical_residual_mean",
              "trainable_parameters", "extra_residual_calls", "checkpoint_sha256",
              "vectors_sha256", "prediction_spot_max_abs_error")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)
    report = {"status": "PASS_GYPJ_PINN_V13_HOLDOUT_REPLAY",
              "jobs": len(rows), "holdout_count": len(q),
              "max_prediction_spot_abs_error": max(r["prediction_spot_max_abs_error"] for r in rows),
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(MANIFEST), "holdout": sha(HOLDOUT),
                                "evaluation": sha(summary_path), "labels": sha(LABELS),
                                "validation": sha(VALIDATION), "table": sha(table),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.out.resolve(), args.table.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "max_prediction_spot_abs_error")}, indent=2))

if __name__ == "__main__":
    main()
