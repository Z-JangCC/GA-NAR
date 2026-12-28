"""Evaluate manuscript-consistent physical and random geometry targets."""
from __future__ import annotations
import argparse
import json
import math
import statistics
from pathlib import Path
import numpy as np
import torch
from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, system_arrays

LOCK = ROOT / "configs/gypj_e06_ieee_dimension_corrected_training_locked_v18.json"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_dimension_corrected_holdout_locked_v18.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_DIMENSION_CORRECTED_HOLDOUT_V18/labels.npz"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_DIMENSION_CORRECTED_V18"
ORIGINAL = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3/original"
VALIDATION = ROOT / "audits/gypj_e06_ieee_dimension_corrected_v18_training_verification.json"
TARGET_AUDIT = ROOT / "audits/gypj_e06_ieee_dimension_corrected_v18_target_verification.json"
MODES = ("original", "physical_corrected", "random_corrected")

def source(mode, seed):
    return ((PARENT, ORIGINAL / str(seed)) if mode == "original"
            else (LOCK, TRAINING / mode / str(seed)))

def model(mode, seed, raw, projector):
    selected = ("original" if mode == "original" else
                "physics" if mode == "physical_corrected" else "generic")
    return make_network("ieee118_acpf", selected, seed, raw, projector)

def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    manifest, parent, holdout, quality, validation, targets = [json.loads(file.read_text()) for file in
        (LOCK, PARENT, HOLDOUT, LABELS.with_name("label_quality.json"), VALIDATION, TARGET_AUDIT)]
    if (manifest["status"] != "LOCKED_E06_IEEE_DIMENSION_CORRECTED_TRAINING_V18" or
            parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            manifest["parent_v3_sha256"] != sha(PARENT) or
            holdout["status"] != "LOCKED_E06_IEEE_DIMENSION_CORRECTED_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values()) or
            validation["status"] != "PASS_E06_IEEE_DIMENSION_CORRECTED_V18_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            validation["source_hashes"]["manifest"] != sha(LOCK) or
            targets["status"] != "PASS_E06_IEEE_DIMENSION_CORRECTED_V18_TARGET_REPLAY"):
        raise ValueError("dimension-corrected evaluation chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (manifest["source_hashes"]["dataset"] != sha(dataset) or
            manifest["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("physical source changed")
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
    for seed in (0, 1, 2):
        for mode in MODES:
            manifest_file, folder = source(mode, seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(manifest_file) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"corrected checkpoint binding differs: {mode}/{seed}")
            network = model(mode, seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    network(torch.as_tensor(part, dtype=torch.float64)).numpy()
                    for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = fixed
            residual = np.asarray([np.linalg.norm(physical.residual(value, parameter)) /
                                   math.sqrt(physical.state_dimension)
                                   for value, parameter in zip(state, q)])
            vector_dir = output / mode / str(seed)
            vector_dir.mkdir(parents=True)
            vectors = vector_dir / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"mode": mode, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "training_wall_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors)})
    summaries = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        summaries[mode] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                           "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                           "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                           "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                           "trainable_parameters": group[0]["trainable_parameters"],
                           "mean_training_wall_sec": statistics.mean(row["training_wall_sec"] for row in group)}
    paired = []
    for seed in (0, 1, 2):
        group = {row["mode"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physical_minus_original_mse": group["physical_corrected"]["standardized_mse"] - group["original"]["standardized_mse"],
                       "physical_minus_random_mse": group["physical_corrected"]["standardized_mse"] - group["random_corrected"]["standardized_mse"],
                       "physical_minus_random_residual": group["physical_corrected"]["physical_residual_mean"] - group["random_corrected"]["physical_residual_mean"]})
    report = {"status": "E06_IEEE_DIMENSION_CORRECTED_V18_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries, "paired": paired,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"manifest": sha(LOCK), "parent": sha(PARENT),
                                "holdout": sha(HOLDOUT), "labels": sha(LABELS),
                                "validation": sha(VALIDATION), "targets": sha(TARGET_AUDIT),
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
