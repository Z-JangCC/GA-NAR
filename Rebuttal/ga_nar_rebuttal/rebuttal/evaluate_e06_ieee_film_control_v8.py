"""Evaluate original, GA-NAR and explicit FiLM on one new holdout."""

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
from rebuttal.run_e06_ieee_film_control_v8 import MANIFEST, ROOT, make_film
from rebuttal.run_e06_joint_operator import sha, system_arrays


HOLDOUT = ROOT / "configs/gypj_e06_ieee_film_holdout_locked_v8.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FILM_HOLDOUT_V8/labels.npz"
QUALITY = LABELS.with_name("label_quality.json")
VALIDATION = ROOT / "audits/gypj_e06_ieee_film_v8_training_verification.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FILM_CONTROL_V8/film"
ORIGINAL = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_SWEEP_V5/softplus/original"
GANR = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_GRID_V7/0p005/physics"
VARIANTS = ("original", "ganr_scale_0p005", "film")


def source(variant, seed):
    if variant == "original":
        return ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json", ORIGINAL / str(seed)
    if variant == "ganr_scale_0p005":
        return ROOT / "configs/gypj_e06_ieee_softplus_grid_v7_0p005_physics_locked.json", GANR / str(seed)
    return MANIFEST, TRAINING / str(seed)


def network(variant, seed, raw, projector):
    if variant == "original": return make_variant("softplus", "original", seed, raw, projector)
    if variant == "ganr_scale_0p005":
        from rebuttal.run_e06_ieee_softplus_scale_grid_v7 import network_at
        return network_at(0.005, "physics", seed, raw, projector)
    return make_film(seed, raw)


def check_locks():
    manifest = json.loads(MANIFEST.read_text()); holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(QUALITY.read_text()); validation = json.loads(VALIDATION.read_text())
    if (manifest["status"] != "LOCKED_E06_IEEE_SOFTPLUS_FILM_CONTROL_V8" or
            validation["status"] != "PASS_E06_IEEE_FILM_V8_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            validation["source_hashes"]["manifest"] != sha(MANIFEST) or
            holdout["status"] != "LOCKED_IEEE_FILM_CONTROL_HOLDOUT_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or quality["labels_sha256"] != sha(LABELS) or
            quality["model_evaluation_started"] or any(quality["exact_input_overlaps"].values())):
        raise ValueError("FiLM evaluation chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    parent = json.loads((ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json").read_text())
    if parent["source_hashes"]["dataset"] != sha(dataset) or parent["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("FiLM source changed")
    return raw, projector, validation


def evaluate(output: Path):
    if output.exists(): raise FileExistsError(output)
    raw, projector, validation = check_locks()
    with np.load(LABELS, allow_pickle=False) as saved: q, z = saved["q"], saved["z"]
    retained, removed = raw["retained_output_indices"].astype(int), raw["removed_output_indices"].astype(int)
    x, target = (q - raw["q_mean"]) / raw["q_scale"], (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    fixed, physical = raw["fixed_output_values"], make_system("ieee118_acpf")
    output.mkdir(parents=True); rows = []
    for variant in VARIANTS:
        for seed in (0, 1, 2):
            manifest, folder = source(variant, seed); checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if metrics["manifest_sha256"] != sha(manifest) or metrics["checkpoint_sha256"] != sha(checkpoint) or metrics["test_or_holdout_used_for_selection"]:
                raise ValueError(f"checkpoint changed: {variant}/{seed}")
            model = network(variant, seed, raw, projector)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([model(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]; state[:, removed] = fixed
            residual = np.asarray([np.linalg.norm(physical.residual(estimate, parameter)) /
                                   math.sqrt(physical.state_dimension) for estimate, parameter in zip(state, q)])
            out_dir = output / variant / str(seed); out_dir.mkdir(parents=True); vectors = out_dir / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction, physical_prediction=state, residual_per_sample=residual)
            rows.append({"variant": variant, "seed": seed, "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()), "trainable_parameters": metrics["trainable_parameters"],
                         "training_wall_sec": metrics["training_wall_sec"], "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors)})
    summaries = {}
    for variant in VARIANTS:
        group = [r for r in rows if r["variant"] == variant]
        summaries[variant] = {"mse_mean": statistics.mean(r["standardized_mse"] for r in group),
                              "mse_sample_sd": statistics.stdev(r["standardized_mse"] for r in group),
                              "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group),
                              "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in group),
                              "trainable_parameters": group[0]["trainable_parameters"]}
    report = {"status": "E06_IEEE_FILM_V8_HOLDOUT_EVALUATED_EXPLORATORY", "holdout_count": len(q),
              "rows": rows, "summaries": summaries, "validation_selected_ga_scale": 0.005,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(MANIFEST), "holdout": sha(HOLDOUT), "labels": sha(LABELS), "validation": sha(VALIDATION), "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n"); return report


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); report = evaluate(args.out.resolve())
    print(json.dumps({"status": report["status"], "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__": main()
