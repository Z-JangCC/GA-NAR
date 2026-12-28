"""Evaluate every frozen same-backbone variant on the locked stress cohorts."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_same_backbone import (
    ROOT, SEEDS, VARIANTS, generic_projector, load_arrays, make_model,
    original_checkpoint, sha)
from rebuttal.run_e06_same_backbone_kuramoto import (
    arrays as kuramoto_arrays, model as kuramoto_model,
    random_projector as kuramoto_projector,
    sources as kuramoto_sources)


def evaluate(system: str, manifest_path: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text())
    labels_dir = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_STRESS_V1" / system
    labels_path, quality_path = labels_dir / "labels.npz", labels_dir / "label_quality.json"
    quality = json.loads(quality_path.read_text())
    if (manifest["status"] != "LOCKED_STRESS_SAMPLES_AND_FROZEN_OPERATOR_MODELS" or
            quality["status"] != "PHYSICAL_STRESS_LABELS_VERIFIED_MODEL_UNEVALUATED" or
            quality["manifest_sha256"] != sha(manifest_path) or
            quality["labels_sha256"] != sha(labels_path) or
            quality["model_evaluation_started"] or any(quality["exact_input_overlaps"].values())):
        raise ValueError("stress cohort is not valid for frozen model evaluation")
    if system == "kuramoto64":
        arrays, _, _, _, projector = kuramoto_arrays()
    else:
        arrays, _, _, _, projector = load_arrays(system)
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    if system == "ieee118_acpf":
        retained = arrays["retained_output_indices"].astype(int)
        removed = arrays["removed_output_indices"].astype(int)
        fixed = arrays["fixed_output_values"]
        state_target = z[:, retained]
    else:
        retained = np.arange(z.shape[1])
        removed = np.empty(0, dtype=int)
        fixed = np.empty(0)
        state_target = z
    x = (q - arrays["q_mean"]) / arrays["q_scale"]
    y = (state_target - arrays["z_mean"]) / arrays["z_scale"]
    physical_system = make_system(system)
    output.mkdir(parents=True)
    rows = []
    for seed in SEEDS:
        if system == "kuramoto64":
            original_path = kuramoto_sources(seed)["backbone"]
            original = kuramoto_model(seed, projector).backbone
        else:
            original_path = original_checkpoint(system, seed)
            original = make_model(system, seed, arrays, projector).backbone
        models = {"original": original}
        checkpoints = {"original": original_path}
        for variant in VARIANTS:
            if system == "kuramoto64":
                chosen = projector if variant == "physics" else kuramoto_projector(projector, seed)
                candidate = kuramoto_model(seed, chosen)
                checkpoint = (ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_KURAMOTO_V1"
                              / variant / str(seed) / "checkpoint.pt")
            else:
                chosen = projector if variant == "physics" else generic_projector(projector, system, seed)
                candidate = make_model(system, seed, arrays, chosen)
                checkpoint = (ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_V1"
                              / system / variant / str(seed) / "checkpoint.pt")
            if manifest["source_hashes"][f"{system}:{variant}_{seed}"] != sha(checkpoint):
                raise ValueError("adapter differs from stress lock")
            candidate.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                                 weights_only=False)["state_dict"])
            models[variant] = candidate
            checkpoints[variant] = checkpoint
        if manifest["source_hashes"][f"{system}:original_{seed}"] != sha(original_path):
            raise ValueError("original operator differs from stress lock")
        for variant, network in models.items():
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    network(torch.as_tensor(part, dtype=torch.float64)).numpy()
                    for part in np.array_split(x, max(1, math.ceil(len(x) / 256)))])
            physical = np.empty((len(q), z.shape[1]), dtype=np.float64)
            physical[:, retained] = prediction * arrays["z_scale"] + arrays["z_mean"]
            if len(removed):
                physical[:, removed] = fixed
            residual = np.asarray([
                np.linalg.norm(physical_system.residual(state, parameter)) /
                math.sqrt(physical_system.state_dimension)
                for state, parameter in zip(physical, q)])
            folder = output / variant / str(seed)
            folder.mkdir(parents=True)
            vectors = folder / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=physical,
                                residual_per_sample=residual)
            rows.append({"system": system, "seed": seed, "variant": variant,
                         "standardized_mse": float(np.mean((prediction - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "checkpoint_sha256": sha(checkpoints[variant]),
                         "vectors_sha256": sha(vectors)})
    summary = {}
    for variant in ("original", *VARIANTS):
        group = [r for r in rows if r["variant"] == variant]
        summary[variant] = {"mse_mean": statistics.mean(r["standardized_mse"] for r in group),
                            "mse_sample_sd": statistics.stdev(r["standardized_mse"] for r in group),
                            "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group),
                            "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in group)}
    paired = []
    for seed in SEEDS:
        group = {r["variant"]: r for r in rows if r["seed"] == seed}
        paired.append({"seed": seed,
                       "physics_minus_generic_mse": group["physics"]["standardized_mse"] - group["generic"]["standardized_mse"],
                       "physics_minus_original_mse": group["physics"]["standardized_mse"] - group["original"]["standardized_mse"],
                       "physics_minus_generic_residual": group["physics"]["physical_residual_mean"] - group["generic"]["physical_residual_mean"]})
    report = {"status": "E06_SAME_BACKBONE_RESPONSE_STRESS_EVALUATED_EXPLORATORY",
              "system": system, "sample_count": len(q), "rows": rows,
              "summary": summary, "paired": paired,
              "physics_mse_wins_vs_generic": sum(r["physics_minus_generic_mse"] < 0 for r in paired),
              "physics_mse_wins_vs_original": sum(r["physics_minus_original_mse"] < 0 for r in paired),
              "model_or_hyperparameter_selection_from_stress": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "source_hashes": {"stress_manifest": sha(manifest_path),
                                "label_quality": sha(quality_path),
                                "labels": sha(labels_path),
                                "code": sha(Path(__file__))},
              "scope": manifest["scope"]}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.system, args.manifest.resolve(), args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "summary", "physics_mse_wins_vs_generic")}, indent=2))


if __name__ == "__main__":
    main()
