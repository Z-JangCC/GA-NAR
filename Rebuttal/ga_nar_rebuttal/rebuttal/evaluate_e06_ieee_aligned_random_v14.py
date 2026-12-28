"""Evaluate physical and valid random descriptors on one new IEEE holdout."""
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

PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
LOCK = ROOT / "configs/gypj_e06_ieee_aligned_random_training_locked_v14.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_aligned_random_holdout_locked_v14.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_HOLDOUT_V14/labels.npz"
PRIOR_TRAIN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3"
RANDOM_TRAIN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_V14"
VALIDATION = ROOT / "audits/gypj_e06_ieee_aligned_random_v14_training_verification.json"
MODES = ("original", "physics", "aligned_random")

def source(mode, seed):
    return ((LOCK, RANDOM_TRAIN / mode / str(seed)) if mode == "aligned_random"
            else (PARENT, PRIOR_TRAIN / mode / str(seed)))

def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    parent, lock, holdout, quality, validation = [json.loads(path.read_text()) for path in
        (PARENT, LOCK, HOLDOUT, LABELS.with_name("label_quality.json"), VALIDATION)]
    if (parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            lock["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_TRAINING_V14" or
            lock["parent_v3_manifest_sha256"] != sha(PARENT) or
            holdout["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(LOCK) or
            quality["labels_sha256"] != sha(LABELS) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            any(quality["exact_input_overlaps"].values()) or
            validation["status"] != "PASS_E06_IEEE_ALIGNED_RANDOM_V14_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            validation["source_hashes"]["manifest"] != sha(LOCK)):
        raise ValueError("aligned-random evaluation chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if parent["source_hashes"]["dataset"] != sha(dataset) or parent["source_hashes"]["geometry"] != sha(geometry):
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
                raise ValueError(f"checkpoint binding differs: {mode}/{seed}")
            network = make_network("ieee118_acpf", "generic" if mode == "aligned_random" else mode,
                                   seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([network(torch.as_tensor(part, dtype=torch.float64)).numpy()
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
                       "physics_minus_original_mse": group["physics"]["standardized_mse"] - group["original"]["standardized_mse"],
                       "physics_minus_aligned_random_mse": group["physics"]["standardized_mse"] - group["aligned_random"]["standardized_mse"],
                       "physics_minus_aligned_random_residual": group["physics"]["physical_residual_mean"] - group["aligned_random"]["physical_residual_mean"]})
    report = {"status": "E06_IEEE_ALIGNED_RANDOM_V14_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries, "paired": paired,
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"parent": sha(PARENT), "manifest": sha(LOCK),
                                "holdout": sha(HOLDOUT), "labels": sha(LABELS),
                                "validation": sha(VALIDATION), "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.out.resolve())
    print(json.dumps({"status": report["status"], "summaries": report["summaries"],
                      "paired": report["paired"]}, indent=2))

if __name__ == "__main__":
    main()
