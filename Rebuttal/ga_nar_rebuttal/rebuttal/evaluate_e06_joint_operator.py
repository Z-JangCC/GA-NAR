"""Evaluate validation-selected jointly trained operator triplets on new labels."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import (
    ROOT, MODES, SEEDS, SYSTEMS, make_network, sha, system_arrays)


def evaluate(system: str, training_lock: Path, holdout_lock: Path,
             training: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    train_manifest = json.loads(training_lock.read_text())
    holdout_manifest = json.loads(holdout_lock.read_text())
    labels_dir = ROOT / "rebuttal_runs/E06_GYPJ_JOINT_HOLDOUT_V1" / system
    labels_path, quality_path = labels_dir / "labels.npz", labels_dir / "label_quality.json"
    quality = json.loads(quality_path.read_text())
    if (train_manifest["status"] != "LOCKED_E06_JOINT_SAME_BACKBONE_OPERATOR_MATRIX" or
            holdout_manifest["status"] != "LOCKED_JOINT_OPERATOR_HOLDOUT_UNEVALUATED" or
            quality["status"] != "JOINT_OPERATOR_REAL_PHYSICAL_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(holdout_lock) or
            quality["labels_sha256"] != sha(labels_path) or
            quality["model_evaluation_started"] or any(quality["exact_input_overlaps"].values())):
        raise ValueError("joint operator training or holdout evidence is incomplete")
    raw, _, _, _, projector, _, _, _ = system_arrays(system)
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    if system == "ieee118_acpf":
        retained = raw["retained_output_indices"].astype(int)
        removed = raw["removed_output_indices"].astype(int)
        fixed = raw["fixed_output_values"]
        target = z[:, retained]
    else:
        retained = np.arange(z.shape[1])
        removed = np.empty(0, dtype=int)
        fixed = np.empty(0)
        target = z
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (target - raw["z_mean"]) / raw["z_scale"]
    physical = make_system(system)
    output.mkdir(parents=True)
    rows = []
    for seed in SEEDS:
        source_job, = (job for job in train_manifest["jobs"]
                       if job["system"] == system and job["seed"] == seed)
        for mode in MODES:
            run_dir = training / system / mode / str(seed)
            checkpoint = run_dir / "checkpoint.pt"
            metrics = json.loads((run_dir / "metrics.json").read_text())
            if (metrics["status"] != "E06_JOINT_OPERATOR_TRAINED_HOLDOUT_UNREAD_EXPLORATORY" or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(training_lock) or
                    metrics["initial_backbone_state_sha256"] != source_job["initial_backbone_state_sha256"] or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"unverified joint operator checkpoint: {system}/{mode}/{seed}")
            network = make_network(system, mode, seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                               weights_only=False)["state_dict"], strict=True)
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    network(torch.as_tensor(part, dtype=torch.float64)).cpu().numpy()
                    for part in np.array_split(x, max(1, math.ceil(len(x) / 256)))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            if len(removed):
                state[:, removed] = fixed
            residual = np.asarray([
                np.linalg.norm(physical.residual(estimate, parameter)) /
                math.sqrt(physical.state_dimension)
                for estimate, parameter in zip(state, q)])
            if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
                raise ValueError(f"nonfinite holdout prediction: {system}/{mode}/{seed}")
            folder = output / mode / str(seed)
            folder.mkdir(parents=True)
            vectors = folder / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"system": system, "mode": mode, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "physical_residual_sample_sd": float(np.std(residual, ddof=1)),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "training_wall_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors)})
    summary = {}
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        summary[mode] = {"mse_mean": statistics.mean(r["standardized_mse"] for r in group),
                         "mse_sample_sd": statistics.stdev(r["standardized_mse"] for r in group),
                         "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group),
                         "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in group),
                         "mean_training_wall_sec": statistics.mean(r["training_wall_sec"] for r in group),
                         "trainable_parameters": group[0]["trainable_parameters"]}
    paired = []
    for seed in SEEDS:
        group = {r["mode"]: r for r in rows if r["seed"] == seed}
        paired.append({"seed": seed,
                       "physics_minus_generic_mse": group["physics"]["standardized_mse"] - group["generic"]["standardized_mse"],
                       "physics_minus_original_mse": group["physics"]["standardized_mse"] - group["original"]["standardized_mse"],
                       "physics_minus_generic_residual": group["physics"]["physical_residual_mean"] - group["generic"]["physical_residual_mean"]})
    report = {"status": "E06_JOINT_OPERATOR_HOLDOUT_EVALUATED_EXPLORATORY",
              "system": system, "holdout_count": len(q), "rows": rows,
              "summary": summary, "paired": paired,
              "physics_mse_wins_vs_generic": sum(r["physics_minus_generic_mse"] < 0 for r in paired),
              "physics_mse_wins_vs_original": sum(r["physics_minus_original_mse"] < 0 for r in paired),
              "identical_initial_operator_backbone_per_seed": True,
              "physics_generic_adapter_capacity_equal": True,
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "source_hashes": {"training_lock": sha(training_lock),
                                "holdout_lock": sha(holdout_lock),
                                "labels": sha(labels_path),
                                "label_quality": sha(quality_path),
                                "code": sha(Path(__file__))},
              "scope": train_manifest["scope"]}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--training-lock", type=Path, required=True)
    parser.add_argument("--holdout-lock", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.system, args.training_lock.resolve(),
                      args.holdout_lock.resolve(), args.training.resolve(),
                      args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "summary", "physics_mse_wins_vs_generic")}, indent=2))


if __name__ == "__main__":
    main()
