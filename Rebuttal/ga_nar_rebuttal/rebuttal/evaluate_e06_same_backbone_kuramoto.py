"""Held-out paired evaluation on the unchanged Kuramoto DeepONet backbone."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_same_backbone import ROOT, sha
from rebuttal.run_e06_same_backbone_kuramoto import (
    SEEDS, VARIANTS, arrays, model, random_projector, sources)


def run(manifest_path: Path, holdout_manifest: Path,
        training: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text())
    quality_path = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1/kuramoto64/label_quality.json"
    labels_path = quality_path.with_name("labels.npz")
    quality = json.loads(quality_path.read_text())
    if (manifest["status"] != "LOCKED_KURAMOTO_SAME_BACKBONE_EXPLORATORY" or
            quality["status"] != "KURAMOTO_PHYSICAL_LABELS_VERIFIED_MODEL_UNEVALUATED" or
            quality["manifest_sha256"] != sha(holdout_manifest) or
            quality["labels_sha256"] != sha(labels_path) or
            quality["model_evaluation_started"] or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("Kuramoto holdout or training manifest is incomplete")
    raw, _, _, _, projector = arrays()
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z - raw["z_mean"]) / raw["z_scale"]
    physical_system = make_system("kuramoto64")
    output.mkdir(parents=True)
    rows = []
    for seed in SEEDS:
        models = {"original": model(seed, projector).backbone}
        checkpoints = {"original": sha(sources(seed)["backbone"])}
        job, = (row for row in manifest["jobs"] if row["seed"] == seed)
        for variant in VARIANTS:
            run_dir = training / variant / str(seed)
            metrics_path = run_dir / "metrics.json"
            checkpoint = run_dir / "checkpoint.pt"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"unverified Kuramoto adapter {variant}/{seed}")
            chosen = projector if variant == "physics" else random_projector(projector, seed)
            network = model(seed, chosen)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"])
            if sum(p.numel() for p in network.parameters() if p.requires_grad) != job["adapter_parameters"]:
                raise ValueError("paired adapter capacity differs")
            models[variant] = network
            checkpoints[variant] = sha(checkpoint)
        original_state = models["original"].state_dict()
        for variant in VARIANTS:
            if not all(torch.equal(value.to(models[variant].backbone.state_dict()[key]),
                                   models[variant].backbone.state_dict()[key])
                       for key, value in original_state.items()):
                raise ValueError("Kuramoto backbone weights are not shared")
        for variant, network in models.items():
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    network(torch.as_tensor(part, dtype=torch.float64)).numpy()
                    for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = prediction * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([
                np.linalg.norm(physical_system.residual(estimate, parameter)) /
                math.sqrt(physical_system.state_dimension)
                for estimate, parameter in zip(state, q)])
            vector_dir = output / variant / str(seed)
            vector_dir.mkdir(parents=True)
            vectors = vector_dir / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"system": "kuramoto64", "seed": seed, "variant": variant,
                         "standardized_test_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_adapter_parameters": job["adapter_parameters"] if variant != "original" else 0,
                         "checkpoint_sha256": checkpoints[variant],
                         "vectors_sha256": sha(vectors)})
    summary = {}
    for variant in ("original", *VARIANTS):
        group = [row for row in rows if row["variant"] == variant]
        summary[variant] = {"mse_mean": statistics.mean(r["standardized_test_mse"] for r in group),
                            "mse_sample_sd": statistics.stdev(r["standardized_test_mse"] for r in group),
                            "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group),
                            "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in group)}
    paired = []
    for seed in SEEDS:
        group = {r["variant"]: r for r in rows if r["seed"] == seed}
        paired.append({"seed": seed,
                       "physics_minus_generic_mse": group["physics"]["standardized_test_mse"] - group["generic"]["standardized_test_mse"],
                       "physics_minus_original_mse": group["physics"]["standardized_test_mse"] - group["original"]["standardized_test_mse"],
                       "physics_minus_generic_residual": group["physics"]["physical_residual_mean"] - group["generic"]["physical_residual_mean"]})
    report = {"status": "E06_KURAMOTO_SAME_BACKBONE_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summary": summary,
              "paired": paired,
              "physics_mse_wins_over_generic": sum(r["physics_minus_generic_mse"] < 0 for r in paired),
              "physics_mse_wins_over_original": sum(r["physics_minus_original_mse"] < 0 for r in paired),
              "shared_pretrained_backbone_exact": True,
              "adapter_parameter_count_equal": True,
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "source_hashes": {"training_manifest": sha(manifest_path),
                                "holdout_manifest": sha(holdout_manifest),
                                "labels": sha(labels_path),
                                "quality": sha(quality_path),
                                "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.manifest.resolve(), args.holdout_manifest.resolve(),
                 args.training.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "summary", "physics_mse_wins_over_generic")}, indent=2))


if __name__ == "__main__":
    main()
