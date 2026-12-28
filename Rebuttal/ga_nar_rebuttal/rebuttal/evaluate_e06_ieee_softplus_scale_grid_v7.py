"""Evaluate the full Softplus scale grid on the new V7 holdout."""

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
from rebuttal.run_e06_ieee_softplus_scale_grid_v7 import (
    CONFIG, INDICES, PARENT, ROOT, SUITE, manifest_path, network_at)
from rebuttal.run_e06_joint_operator import sha, system_arrays


HOLDOUT = ROOT / "configs/gypj_e06_ieee_softplus_grid_holdout_locked_v7.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_GRID_HOLDOUT_V7/labels.npz"
VALIDATION = ROOT / "audits/gypj_e06_ieee_softplus_grid_v7_training_verification.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_GRID_V7"
OLD_V5 = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_SWEEP_V5/softplus"
VARIANTS = ("original", "scale_0p001_physics", "scale_0p001_noaux",
            "scale_0p003_physics", "scale_0p003_noaux",
            "scale_0p005_physics", "scale_0p005_noaux",
            "scale_0p01_physics", "scale_0p01_noaux",
            "scale_0p03_physics", "scale_0p03_noaux",
            "scale_0p1_physics", "scale_0p1_noaux")


def parse_variant(variant: str):
    if variant == "original":
        return None, "original", OLD_V5 / "original"
    _, scale_label, mode = variant.split("_")
    scale = float(scale_label.replace("p", "."))
    if scale in (0.01,):
        return scale, mode, OLD_V5 / mode
    if scale == 0.1:
        return scale, mode, ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_V6" / mode
    return scale, mode, TRAINING / scale_label / mode


def model(variant, seed, raw, projector):
    scale, mode, _ = parse_variant(variant)
    if scale is None:
        return make_variant("softplus", "original", seed, raw, projector)
    if scale in (0.01, 0.1):
        from rebuttal.run_e06_ieee_softplus_scale_v6 import network as old_network
        return old_network(mode, seed, raw, projector, scale)
    return network_at(scale, mode, seed, raw, projector)


def check_locks():
    suite, config = json.loads(SUITE.read_text()), json.loads(CONFIG.read_text())
    holdout, quality = (json.loads(path.read_text()) for path in
                        (HOLDOUT, LABELS.with_name("label_quality.json")))
    validation = json.loads(VALIDATION.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_SOFTPLUS_SCALE_GRID_V7_BEFORE_TRAINING" or
            validation["status"] != "PASS_E06_IEEE_SOFTPLUS_SCALE_GRID_V7_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            validation["source_hashes"]["suite"] != sha(SUITE) or
            holdout["status"] != "LOCKED_IEEE_SOFTPLUS_SCALE_GRID_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(SUITE) or
            quality["manifest_sha256"] != sha(HOLDOUT) or quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values()) or quality["model_evaluation_started"]):
        raise ValueError("V7 evidence chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    parent = json.loads(PARENT.read_text())
    if parent["source_hashes"]["dataset"] != sha(dataset) or parent["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("V7 source changed")
    return raw, projector, validation


def evaluate(output: Path):
    if output.exists():
        raise FileExistsError(output)
    raw, projector, validation = check_locks()
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained, removed = raw["retained_output_indices"].astype(int), raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    x, target = (q - raw["q_mean"]) / raw["q_scale"], (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    output.mkdir(parents=True)
    rows = []
    for variant in VARIANTS:
        scale, mode, folder_root = parse_variant(variant)
        for seed in (0, 1, 2):
            folder = folder_root / str(seed)
            manifest = (ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json"
                        if variant == "original" else
                        ROOT / f"configs/gypj_e06_ieee_activation_v5_softplus_{mode}_locked.json"
                        if scale == 0.01 else
                        ROOT / f"configs/gypj_e06_ieee_softplus_scale_v6_{mode}_locked.json"
                        if scale == 0.1 else manifest_path(scale, mode))
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["manifest_sha256"] != sha(manifest) or metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"V7 evaluation checkpoint changed: {variant}/{seed}")
            network_model = model(variant, seed, raw, projector)
            network_model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            network_model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([network_model(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = fixed
            residual = np.asarray([np.linalg.norm(physical.residual(estimate, parameter)) /
                                   math.sqrt(physical.state_dimension) for estimate, parameter in zip(state, q)])
            out_dir = output / variant / str(seed)
            out_dir.mkdir(parents=True)
            vectors = out_dir / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction, physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"variant": variant, "scale": scale, "mode": mode, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "training_wall_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors)})
    summaries = {}
    for variant in VARIANTS:
        group = [row for row in rows if row["variant"] == variant]
        summaries[variant] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                              "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                              "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                              "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                              "trainable_parameters": group[0]["trainable_parameters"]}
    report = {"status": "E06_IEEE_SOFTPLUS_SCALE_GRID_V7_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries,
              "validation_selected_new_scale": min(
                  (scale for scale in (0.001, 0.003, 0.005, 0.03)),
                  key=lambda scale: statistics.mean(row["validation_mse"] for row in validation["rows"]
                                                   if row["scale"] == scale and row["mode"] == "physics")),
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"suite": sha(SUITE), "holdout": sha(HOLDOUT), "labels": sha(LABELS),
                                "validation": sha(VALIDATION), "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.out.resolve())
    print(json.dumps({"status": report["status"], "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__":
    main()
