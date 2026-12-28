"""Evaluate all same-DeepONet activations and adapters on the locked holdout."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_ieee_activation_sweep_v5 import (
    CONFIG, PARENT, ROOT, make_variant, manifest_path)
from rebuttal.run_e06_joint_operator import make_network, sha, system_arrays


SUITE = ROOT / "configs/gypj_e06_ieee_activation_sweep_locked_v5.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_activation_holdout_locked_v5.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_HOLDOUT_V5/labels.npz"
VALIDATION = ROOT / "audits/gypj_e06_ieee_activation_v5_training_verification.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_SWEEP_V5"
V3_TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3"
V4 = ROOT / "configs/gypj_e06_ieee_capacity_controls_locked_v4.json"
V4_TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_CONTROLS_V4"
ACTIVATIONS = ("gelu", "relu", "silu", "softplus")
MODES = ("original", "physics", "noaux")


def source(activation: str, mode: str, seed: int):
    if activation == "gelu":
        if mode == "noaux":
            return V4, V4_TRAINING / "true_projector_no_aux" / str(seed)
        return PARENT, V3_TRAINING / mode / str(seed)
    return manifest_path(ROOT / "configs", activation, mode), TRAINING / activation / mode / str(seed)


def model(activation: str, mode: str, seed: int, raw, projector):
    if activation == "gelu":
        translated = "physics" if mode == "noaux" else mode
        return make_network("ieee118_acpf", translated, seed, raw, projector)
    return make_variant(activation, mode, seed, raw, projector)


def check_locks():
    config, suite = json.loads(CONFIG.read_text()), json.loads(SUITE.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(LABELS.with_name("label_quality.json").read_text())
    validation = json.loads(VALIDATION.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_ACTIVATION_SWEEP_V5_BEFORE_TRAINING" or
            suite["config_sha256"] != sha(CONFIG) or
            validation["status"] != "PASS_E06_IEEE_ACTIVATION_V5_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            validation["source_hashes"]["suite"] != sha(SUITE) or
            validation["source_hashes"]["holdout_lock"] != sha(HOLDOUT) or
            validation["test_or_holdout_used_for_selection"] or
            holdout["status"] != "LOCKED_IEEE_ACTIVATION_SWEEP_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(SUITE) or
            quality["status"] != "LOWLABEL_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            quality["model_evaluation_started"] or any(quality["exact_input_overlaps"].values()) or
            set(config["activations"] + [config["reused_activation"]]) != set(ACTIVATIONS)):
        raise ValueError("activation evaluation differs from prelock/validation")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    parent = json.loads(PARENT.read_text())
    if (parent["source_hashes"]["dataset"] != sha(dataset) or
            parent["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("source dataset or geometry changed")
    return raw, projector, validation


def evaluate(output: Path):
    if output.exists():
        raise FileExistsError(output)
    raw, projector, validation = check_locks()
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
    for activation in ACTIVATIONS:
        for mode in MODES:
            for seed in (0, 1, 2):
                manifest, folder = source(activation, mode, seed)
                metrics = json.loads((folder / "metrics.json").read_text())
                checkpoint = folder / "checkpoint.pt"
                if (metrics["manifest_sha256"] != sha(manifest) or
                        metrics["checkpoint_sha256"] != sha(checkpoint) or
                        metrics["test_or_holdout_used_for_selection"]):
                    raise ValueError(f"activation checkpoint changed: {activation}/{mode}/{seed}")
                network = model(activation, mode, seed, raw, projector)
                network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                                   weights_only=False)["state_dict"], strict=True)
                network.double().eval()
                with torch.no_grad():
                    prediction = np.concatenate([
                        network(torch.as_tensor(part, dtype=torch.float64)).numpy()
                        for part in np.array_split(x, math.ceil(len(x) / 256))])
                state = np.empty((len(q), z.shape[1]), dtype=np.float64)
                state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
                state[:, removed] = fixed
                residual = np.asarray([
                    np.linalg.norm(physical.residual(estimate, parameter)) /
                    math.sqrt(physical.state_dimension)
                    for estimate, parameter in zip(state, q)])
                vector_dir = output / activation / mode / str(seed)
                vector_dir.mkdir(parents=True)
                vectors = vector_dir / "vectors.npz"
                np.savez_compressed(vectors, prediction_std=prediction,
                                    physical_prediction=state, residual_per_sample=residual)
                rows.append({"activation": activation, "mode": mode, "seed": seed,
                             "standardized_mse": float(np.mean((prediction - target) ** 2)),
                             "physical_residual_mean": float(residual.mean()),
                             "trainable_parameters": metrics["trainable_parameters"],
                             "best_validation_mse": metrics["best_validation_mse"],
                             "training_wall_sec": metrics["training_wall_sec"],
                             "checkpoint_sha256": sha(checkpoint),
                             "vectors_sha256": sha(vectors)})
    summaries = {}
    paired = []
    for activation in ACTIVATIONS:
        summaries[activation] = {}
        for mode in MODES:
            group = [row for row in rows if row["activation"] == activation and row["mode"] == mode]
            summaries[activation][mode] = {
                "mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                "trainable_parameters": group[0]["trainable_parameters"],
                "training_wall_sec_mean": statistics.mean(row["training_wall_sec"] for row in group)}
        for seed in (0, 1, 2):
            group = {row["mode"]: row for row in rows
                     if row["activation"] == activation and row["seed"] == seed}
            paired.append({"activation": activation, "seed": seed,
                           "physics_minus_original_mse": group["physics"]["standardized_mse"] - group["original"]["standardized_mse"],
                           "physics_minus_noaux_mse": group["physics"]["standardized_mse"] - group["noaux"]["standardized_mse"],
                           "physics_minus_original_residual": group["physics"]["physical_residual_mean"] - group["original"]["physical_residual_mean"],
                           "physics_minus_noaux_residual": group["physics"]["physical_residual_mean"] - group["noaux"]["physical_residual_mean"]})
    report = {"status": "E06_IEEE_ACTIVATION_V5_PHYSICAL_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries,
              "paired": paired,
              "validation_selected_original_activation": validation["validation_selected_original_activation"],
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"suite": sha(SUITE), "holdout_lock": sha(HOLDOUT),
                                "labels": sha(LABELS), "quality": sha(LABELS.with_name("label_quality.json")),
                                "validation": sha(VALIDATION), "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.out.resolve())
    print(json.dumps({"status": report["status"],
                      "validation_selected_original_activation": report["validation_selected_original_activation"],
                      "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__":
    main()
