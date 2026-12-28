"""Evaluate original and both Softplus DeepONet adapter scales on a fresh holdout."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_ieee_activation_sweep_v5 import make_variant
from rebuttal.run_e06_ieee_softplus_scale_v6 import ROOT, SUITE, manifest_path, network
from rebuttal.run_e06_joint_operator import sha, system_arrays


HOLDOUT = ROOT / "configs/gypj_e06_ieee_softplus_holdout_locked_v6.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_HOLDOUT_V6/labels.npz"
VALIDATION = ROOT / "audits/gypj_e06_ieee_softplus_v6_training_verification.json"
V5_TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_SWEEP_V5/softplus"
V6_TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_V6"
VARIANTS = ("original", "physics_0p01", "noaux_0p01", "physics_0p1", "noaux_0p1")


def source(variant: str, seed: int):
    if variant == "original":
        mode, scale = "original", None
        return (ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json",
                V5_TRAINING / mode / str(seed), mode, scale)
    mode, scale_label = variant.split("_")
    if scale_label == "0p01":
        return (ROOT / f"configs/gypj_e06_ieee_activation_v5_softplus_{mode}_locked.json",
                V5_TRAINING / mode / str(seed), mode, 0.01)
    return manifest_path(mode), V6_TRAINING / mode / str(seed), mode, 0.1


def model(variant: str, seed: int, raw, projector):
    _, _, mode, scale = source(variant, seed)
    if scale is None or scale == 0.01:
        return make_variant("softplus", mode, seed, raw, projector)
    return network(mode, seed, raw, projector, scale)


def check_locks():
    suite, holdout = json.loads(SUITE.read_text()), json.loads(HOLDOUT.read_text())
    quality = json.loads(LABELS.with_name("label_quality.json").read_text())
    validation = json.loads(VALIDATION.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_SOFTPLUS_SCALE_V6_BEFORE_TRAINING" or
            validation["status"] != "PASS_E06_IEEE_SOFTPLUS_V6_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            validation["source_hashes"]["suite"] != sha(SUITE) or
            validation["source_hashes"]["holdout_lock"] != sha(HOLDOUT) or
            validation["test_or_holdout_used_for_selection"] or
            holdout["status"] != "LOCKED_IEEE_SOFTPLUS_SCALE_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(SUITE) or
            quality["status"] != "LOWLABEL_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            quality["model_evaluation_started"] or any(quality["exact_input_overlaps"].values())):
        raise ValueError("Softplus scale holdout not independent or validation not replayed")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    for mode in ("physics", "noaux"):
        manifest = json.loads(manifest_path(mode).read_text())
        if (manifest["source_hashes"]["dataset"] != sha(dataset) or
                manifest["source_hashes"]["geometry"] != sha(geometry)):
            raise ValueError("Softplus source dataset/geometry changed")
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
    for variant in VARIANTS:
        for seed in (0, 1, 2):
            manifest, folder, _, _ = source(variant, seed)
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["manifest_sha256"] != sha(manifest) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"Softplus checkpoint changed: {variant}/{seed}")
            network = model(variant, seed, raw, projector)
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
            vector_dir = output / variant / str(seed)
            vector_dir.mkdir(parents=True)
            vectors = vector_dir / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"variant": variant, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "best_validation_mse": metrics["best_validation_mse"],
                         "training_wall_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors)})
    summaries = {}
    for variant in VARIANTS:
        group = [row for row in rows if row["variant"] == variant]
        summaries[variant] = {
            "mse_mean": statistics.mean(row["standardized_mse"] for row in group),
            "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
            "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
            "trainable_parameters": group[0]["trainable_parameters"],
            "training_wall_sec_mean": statistics.mean(row["training_wall_sec"] for row in group)}
    paired = []
    for seed in (0, 1, 2):
        group = {row["variant"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed, **{
            f"{variant}_minus_original_mse": group[variant]["standardized_mse"] -
                                             group["original"]["standardized_mse"]
            for variant in VARIANTS if variant != "original"}})
    report = {"status": "E06_IEEE_SOFTPLUS_V6_PHYSICAL_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries,
              "paired": paired, "validation_selected_scale": validation["validation_selected_scale"],
              "test_or_holdout_used_for_selection": False, "geometry_gate_certified": False,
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
    print(json.dumps({"status": report["status"], "validation_selected_scale": report["validation_selected_scale"],
                      "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__":
    main()
