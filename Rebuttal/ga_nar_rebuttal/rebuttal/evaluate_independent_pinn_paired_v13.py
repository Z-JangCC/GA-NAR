"""Evaluate the locked PINN three-way comparison on its fresh holdout."""
from __future__ import annotations
import argparse
import json
import math
import statistics
from pathlib import Path
import numpy as np
import torch
from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_independent_pinn_paired_v13 import MANIFEST, STATUS, make_model

HOLDOUT = ROOT / "configs/gypj_e06_independent_pinn_paired_holdout_locked_v13.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_HOLDOUT_V13/labels.npz"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_V13"
VALIDATION = ROOT / "audits/gypj_independent_pinn_paired_v13_training_verification.json"

def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    manifest, lock, quality, audit = [json.loads(path.read_text()) for path in
                                      (MANIFEST, HOLDOUT, LABELS.with_name("label_quality.json"), VALIDATION)]
    if (manifest["status"] != STATUS or
            lock["status"] != "LOCKED_INDEPENDENT_PINN_PAIRED_HOLDOUT_UNEVALUATED" or
            lock["source_hashes"]["training_lock"] != sha(MANIFEST) or
            quality["status"] != "LOWLABEL_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values()) or
            audit["status"] != "PASS_GYPJ_PINN_V13_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            audit["source_hashes"]["manifest"] != sha(MANIFEST)):
        raise ValueError("PINN holdout evidence chain differs")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    output.mkdir(parents=True)
    rows = []
    for seed in manifest["config"]["seeds"]:
        for mode in manifest["config"]["modes"]:
            folder = TRAINING / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(MANIFEST) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"PINN checkpoint metadata changed: {mode}/{seed}")
            model = make_model(mode, seed, projector)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    model(torch.as_tensor(part, dtype=torch.float64)).numpy()
                    for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = fixed
            residual = np.asarray([
                np.linalg.norm(physical.residual(y, parameter)) /
                math.sqrt(physical.state_dimension)
                for y, parameter in zip(state, q)])
            vectors_dir = output / mode / str(seed)
            vectors_dir.mkdir(parents=True)
            vectors = vectors_dir / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"mode": mode, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "extra_residual_calls": metrics["extra_residual_calls"],
                         "training_wall_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors)})
    summaries = {}
    for mode in manifest["config"]["modes"]:
        group = [row for row in rows if row["mode"] == mode]
        summaries[mode] = {"mse_mean": statistics.mean(r["standardized_mse"] for r in group),
                           "mse_sample_sd": statistics.stdev(r["standardized_mse"] for r in group),
                           "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group),
                           "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in group),
                           "trainable_parameters": group[0]["trainable_parameters"],
                           "extra_residual_calls": group[0]["extra_residual_calls"],
                           "mean_training_wall_sec": statistics.mean(r["training_wall_sec"] for r in group)}
    paired = []
    for seed in manifest["config"]["seeds"]:
        group = {row["mode"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physical_minus_original_mse": group["physical"]["standardized_mse"] - group["original"]["standardized_mse"],
                       "physical_minus_random_mse": group["physical"]["standardized_mse"] - group["random_projector"]["standardized_mse"],
                       "physical_minus_original_residual": group["physical"]["physical_residual_mean"] - group["original"]["physical_residual_mean"],
                       "physical_minus_random_residual": group["physical"]["physical_residual_mean"] - group["random_projector"]["physical_residual_mean"]})
    report = {"status": "E06_GYPJ_PINN_V13_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries, "paired": paired,
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"manifest": sha(MANIFEST), "holdout": sha(HOLDOUT),
                                "labels": sha(LABELS), "validation": sha(VALIDATION),
                                "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.out.resolve())
    print(json.dumps({"status": result["status"], "summaries": result["summaries"],
                      "paired": result["paired"]}, indent=2))

if __name__ == "__main__":
    main()
