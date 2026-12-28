"""Independent replay of the paired same-backbone operator experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_same_backbone import (
    ROOT, SEEDS, SYSTEMS, VARIANTS, generic_projector, load_arrays,
    make_model, original_checkpoint, sha)


def verify(system: str, manifest_path: Path, training: Path,
           evaluation: Path, output: Path, table: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    summary_path = evaluation / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "E06_SAME_BACKBONE_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["system"] != system or summary["source_hashes"]["training_manifest"] != sha(manifest_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("evaluation summary is incomplete")
    labels_path = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1" / system / "labels.npz"
    if summary["source_hashes"]["labels"] != sha(labels_path):
        raise ValueError("real-solver holdout changed")
    arrays, _, _, _, projector = load_arrays(system)
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    if system == "ieee118_acpf":
        state_target = z[:, arrays["retained_output_indices"].astype(int)]
    else:
        state_target = z
    x = (q - arrays["q_mean"]) / arrays["q_scale"]
    y = (state_target - arrays["z_mean"]) / arrays["z_scale"]
    system_impl = make_system(system)
    rows = []
    for seed in SEEDS:
        job, = (item for item in manifest["jobs"]
                if item["system"] == system and item["seed"] == seed)
        model_by_variant = {"original": make_model(system, seed, arrays, projector).backbone}
        baseline_sha = sha(original_checkpoint(system, seed))
        if job["backbone_checkpoint_sha256"] != baseline_sha:
            raise ValueError("frozen original operator checkpoint changed")
        for variant in VARIANTS:
            path = training / system / variant / str(seed)
            metrics = json.loads((path / "metrics.json").read_text())
            checkpoint = path / "checkpoint.pt"
            if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["adapter_parameters"] != job["adapter_parameters"] or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"invalid trained adapter: {system}/{variant}/{seed}")
            chosen = projector if variant == "physics" else generic_projector(projector, system, seed)
            model = make_model(system, seed, arrays, chosen)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"])
            model_by_variant[variant] = model
            assert sum(p.numel() for p in model.parameters() if p.requires_grad) == job["adapter_parameters"]
        for variant in ("original", *VARIANTS):
            model = model_by_variant[variant].double().eval()
            saved, = (row for row in summary["rows"]
                      if row["seed"] == seed and row["variant"] == variant)
            vector_path = evaluation / variant / str(seed) / "vectors.npz"
            if saved["vectors_sha256"] != sha(vector_path):
                raise ValueError("stored prediction vector hash changed")
            with np.load(vector_path, allow_pickle=False) as vectors:
                pred = vectors["prediction_std"]
                physical = vectors["physical_prediction"]
                residual = vectors["residual_per_sample"]
            if (pred.shape != y.shape or physical.shape != z.shape or
                    residual.shape != (len(q),) or not np.isfinite(pred).all() or
                    not np.isfinite(residual).all()):
                raise ValueError("invalid saved holdout vector shape or finite status")
            spots = (0, len(q) // 2, len(q) - 1)
            with torch.no_grad():
                replay = model(torch.as_tensor(x[list(spots)], dtype=torch.float64)).numpy()
            prediction_error = float(np.max(np.abs(replay - pred[list(spots)])))
            residual_error = max(abs(float(np.linalg.norm(system_impl.residual(physical[i], q[i])) /
                                           math.sqrt(system_impl.state_dimension)) - residual[i])
                                 for i in spots)
            mse = float(np.mean((pred - y) ** 2))
            residual_mean = float(residual.mean())
            if (prediction_error > 2e-8 or residual_error > 1e-10 or
                    abs(mse - saved["standardized_test_mse"]) > 1e-12 or
                    abs(residual_mean - saved["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"replay failed: {system}/{variant}/{seed}")
            rows.append({"system": system, "seed": seed, "variant": variant,
                         "standardized_test_mse": mse,
                         "physical_residual_mean": residual_mean,
                         "trainable_adapter_parameters": saved["trainable_adapter_parameters"],
                         "prediction_spot_max_abs_error": prediction_error,
                         "residual_spot_max_abs_error": residual_error,
                         "vectors_sha256": sha(vector_path)})
    if len(rows) != 9:
        raise ValueError("not all paired original/physics/generic rows were verified")
    paired = []
    for seed in SEEDS:
        data = {row["variant"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physics_minus_generic_mse": data["physics"]["standardized_test_mse"] - data["generic"]["standardized_test_mse"],
                       "physics_minus_original_mse": data["physics"]["standardized_test_mse"] - data["original"]["standardized_test_mse"],
                       "physics_minus_generic_residual": data["physics"]["physical_residual_mean"] - data["generic"]["physical_residual_mean"]})
    result = {"status": "PASS_E06_SAME_BACKBONE_CHECKPOINT_VECTOR_REPLAY",
              "system": system, "jobs": len(rows), "seeds": list(SEEDS),
              "paired": paired,
              "max_prediction_spot_abs_error": max(r["prediction_spot_max_abs_error"] for r in rows),
              "max_residual_spot_abs_error": max(r["residual_spot_max_abs_error"] for r in rows),
              "physics_mse_wins_over_generic": sum(r["physics_minus_generic_mse"] < 0 for r in paired),
              "physics_mse_wins_over_original": sum(r["physics_minus_original_mse"] < 0 for r in paired),
              "same_backbone_and_equal_adapter_capacity": True,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(manifest_path),
                                "evaluation": sha(summary_path),
                                "holdout": sha(labels_path),
                                "verifier": sha(Path(__file__))}}
    table.parent.mkdir(parents=True, exist_ok=True)
    columns = ("system", "seed", "variant", "standardized_test_mse",
               "physical_residual_mean", "trainable_adapter_parameters", "vectors_sha256")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    result["per_seed_table_sha256"] = sha(table)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.system, args.manifest.resolve(), args.training.resolve(),
                    args.evaluation.resolve(), args.out.resolve(), args.table.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "jobs", "max_prediction_spot_abs_error",
                       "physics_mse_wins_over_generic")}, indent=2))


if __name__ == "__main__":
    main()
