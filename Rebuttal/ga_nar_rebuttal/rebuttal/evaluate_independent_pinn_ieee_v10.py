"""Evaluate independent PINN alongside same-backbone controls."""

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
from rebuttal.run_e06_ieee_film_control_v8 import make_film
from rebuttal.independent_pinn_ieee_v10 import IndependentPINN, MANIFEST, ROOT
from rebuttal.run_e06_joint_operator import sha, system_arrays

HOLDOUT = ROOT / "configs/gypj_e06_ieee_independent_pinn_holdout_locked_v10.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_HOLDOUT_V10/labels.npz"
PINN = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_V10"
ORIGINAL = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_SWEEP_V5/softplus/original"
GANR = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_GRID_V7/0p005/physics"
FILM = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FILM_CONTROL_V8/film"
VARIANTS = ("original_deeponet", "ganr_scale_0p005", "film", "independent_pinn")


def source(variant, seed):
    if variant == "original_deeponet":
        return ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json", ORIGINAL / str(seed)
    if variant == "ganr_scale_0p005":
        return ROOT / "configs/gypj_e06_ieee_softplus_grid_v7_0p005_physics_locked.json", GANR / str(seed)
    if variant == "film":
        return ROOT / "configs/gypj_e06_ieee_film_control_locked_v8.json", FILM / str(seed)
    return MANIFEST, PINN / str(seed)


def make_model(variant, seed, raw, projector):
    if variant == "original_deeponet":
        return make_variant("softplus", "original", seed, raw, projector)
    if variant == "ganr_scale_0p005":
        from rebuttal.run_e06_ieee_softplus_scale_grid_v7 import network_at
        return network_at(0.005, "physics", seed, raw, projector)
    if variant == "film":
        return make_film(seed, raw)
    return IndependentPINN()


def check():
    manifest = json.loads(MANIFEST.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads((LABELS.with_name("label_quality.json")).read_text())
    if (manifest["status"] != "LOCKED_E06_INDEPENDENT_PINN_MLP_V10" or
            holdout["status"] != "LOCKED_INDEPENDENT_PINN_HOLDOUT_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("PINN evaluation chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    parent = json.loads((ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json").read_text())
    if parent["source_hashes"]["dataset"] != sha(dataset) or parent["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("source changed")
    return raw, projector


def evaluate(output: Path):
    raw, projector = check()
    with np.load(LABELS, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    fixed = raw["fixed_output_values"]
    physical = make_system("ieee118_acpf")
    output.mkdir(parents=True)
    rows = []
    for variant in VARIANTS:
        for seed in (0, 1, 2):
            manifest, folder = source(variant, seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            network = make_model(variant, seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([network(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = fixed
            residual = np.asarray([np.linalg.norm(physical.residual(a, b)) /
                                   math.sqrt(physical.state_dimension) for a, b in zip(state, q)])
            vector_dir = output / variant / str(seed); vector_dir.mkdir(parents=True)
            vectors = vector_dir / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"variant": variant, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "extra_residual_calls": metrics.get("extra_residual_calls", 0),
                         "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors)})
    summaries = {}
    for variant in VARIANTS:
        group = [row for row in rows if row["variant"] == variant]
        summaries[variant] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                              "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                              "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                              "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                              "trainable_parameters": group[0]["trainable_parameters"],
                              "extra_residual_calls": group[0]["extra_residual_calls"]}
    report = {"status": "E06_INDEPENDENT_PINN_V10_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(MANIFEST), "holdout": sha(HOLDOUT),
                                "labels": sha(LABELS), "code": sha(Path(__file__))}}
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
