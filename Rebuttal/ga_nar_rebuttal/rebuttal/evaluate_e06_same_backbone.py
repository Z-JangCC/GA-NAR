"""One-time held-out evaluation of paired operator-backbone plug-in models."""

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
    ROOT, SEEDS, SYSTEMS, VARIANTS, dataset_path, load_arrays,
    make_model, original_checkpoint, sha)


def run(system: str, manifest_path: Path, holdout_manifest: Path,
        training: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text())
    holdout_lock = json.loads(holdout_manifest.read_text())
    labels_dir = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1" / system
    labels_path = labels_dir / "labels.npz"
    quality_path = labels_dir / "label_quality.json"
    quality = json.loads(quality_path.read_text())
    if (manifest["status"] != "LOCKED_SAME_BACKBONE_OPERATOR_ADAPTER_EXPLORATORY" or
            quality["status"] != "REAL_SOLVER_LABELS_VERIFIED_MODEL_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels_path) or
            quality["manifest_sha256"] != sha(holdout_manifest) or
            quality["model_evaluation_started"] or any(quality["exact_input_overlaps"].values())):
        raise ValueError("same-backbone manifests or real-solver labels are not verified")
    arrays, _, _, _, projector = load_arrays(system)
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    if system == "ieee118_acpf":
        retained = arrays["retained_output_indices"].astype(int)
        removed = arrays["removed_output_indices"].astype(int)
        fixed = arrays["fixed_output_values"]
        target = z[:, retained]
    else:
        retained = np.arange(z.shape[1])
        removed = np.empty(0, dtype=int)
        fixed = np.empty(0)
        target = z
    x = (q - arrays["q_mean"]) / arrays["q_scale"]
    y = (target - arrays["z_mean"]) / arrays["z_scale"]
    physics = make_system(system)
    output.mkdir(parents=True)
    rows = []
    for seed in SEEDS:
        source_job, = (job for job in manifest["jobs"]
                       if job["system"] == system and job["seed"] == seed)
        models = {"original": make_model(system, seed, arrays, projector).backbone}
        checkpoint_hashes = {"original": sha(original_checkpoint(system, seed))}
        for variant in VARIANTS:
            folder = training / system / variant / str(seed)
            metrics_path = folder / "metrics.json"
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"trained {system}/{seed}/{variant} is not locked")
            model = make_model(system, seed, arrays,
                               projector if variant == "physics" else
                               __import__("rebuttal.run_e06_same_backbone", fromlist=["generic_projector"]).generic_projector(projector, system, seed))
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
            model.load_state_dict(state, strict=True)
            if sum(p.numel() for p in model.parameters() if p.requires_grad) != source_job["adapter_parameters"]:
                raise ValueError("capacity changed since prelock")
            models[variant] = model
            checkpoint_hashes[variant] = sha(checkpoint)
        # The shared backbone weights and buffers are identical in every row.
        backbone_state = models["original"].state_dict()
        for variant in VARIANTS:
            if not all(torch.equal(backbone_state[key].to(models[variant].backbone.state_dict()[key]),
                                   models[variant].backbone.state_dict()[key])
                       for key in backbone_state):
                raise ValueError(f"paired backbone differs: {system}/{seed}/{variant}")
        for variant, model in models.items():
            model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    model(torch.as_tensor(part, dtype=torch.float64)).cpu().numpy()
                    for part in np.array_split(x, max(1, math.ceil(len(x) / 256)))])
            physical = np.empty((len(q), z.shape[1]), dtype=np.float64)
            physical[:, retained] = prediction * arrays["z_scale"] + arrays["z_mean"]
            if len(removed):
                physical[:, removed] = fixed
            residual = np.asarray([
                np.linalg.norm(physics.residual(state, parameter)) /
                math.sqrt(physics.state_dimension)
                for state, parameter in zip(physical, q)])
            if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
                raise ValueError(f"nonfinite evaluation: {system}/{seed}/{variant}")
            vector_dir = output / variant / str(seed)
            vector_dir.mkdir(parents=True)
            vector_path = vector_dir / "vectors.npz"
            np.savez_compressed(vector_path, prediction_std=prediction,
                                physical_prediction=physical,
                                residual_per_sample=residual)
            rows.append({"system": system, "seed": seed, "variant": variant,
                         "standardized_test_mse": float(np.mean((prediction - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "physical_residual_sample_sd": float(np.std(residual, ddof=1)),
                         "total_real_parameters": source_job["backbone_parameters"]
                                                  + (source_job["adapter_parameters"] if variant != "original" else 0),
                         "trainable_adapter_parameters": source_job["adapter_parameters"] if variant != "original" else 0,
                         "checkpoint_sha256": checkpoint_hashes[variant],
                         "vectors_sha256": sha(vector_path)})
    summary = {}
    for variant in ("original", *VARIANTS):
        group = [row for row in rows if row["variant"] == variant]
        summary[variant] = {
            "mse_mean": statistics.mean(row["standardized_test_mse"] for row in group),
            "mse_sample_sd": statistics.stdev(row["standardized_test_mse"] for row in group),
            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
            "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group)}
    paired = []
    for seed in SEEDS:
        by_variant = {row["variant"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physics_minus_generic_mse": by_variant["physics"]["standardized_test_mse"] - by_variant["generic"]["standardized_test_mse"],
                       "physics_minus_generic_residual": by_variant["physics"]["physical_residual_mean"] - by_variant["generic"]["physical_residual_mean"],
                       "physics_minus_original_mse": by_variant["physics"]["standardized_test_mse"] - by_variant["original"]["standardized_test_mse"]})
    report = {"status": "E06_SAME_BACKBONE_HOLDOUT_EVALUATED_EXPLORATORY",
              "system": system, "holdout_count": len(q), "rows": rows,
              "summary": summary, "paired": paired,
              "physics_mse_wins_over_generic": sum(row["physics_minus_generic_mse"] < 0 for row in paired),
              "physics_residual_wins_over_generic": sum(row["physics_minus_generic_residual"] < 0 for row in paired),
              "physics_mse_wins_over_original": sum(row["physics_minus_original_mse"] < 0 for row in paired),
              "shared_pretrained_backbone_exact": True,
              "adapter_parameter_count_equal": True,
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "source_hashes": {"training_manifest": sha(manifest_path),
                                "holdout_manifest": sha(holdout_manifest),
                                "labels": sha(labels_path),
                                "label_quality": sha(quality_path),
                                "code": sha(Path(__file__))},
              "claim_boundary": manifest["claim_boundary"]}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.system, args.manifest.resolve(), args.holdout_manifest.resolve(),
                 args.training.resolve(), args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "summary", "physics_mse_wins_over_generic",
                       "physics_residual_wins_over_generic")}, indent=2))


if __name__ == "__main__":
    main()
