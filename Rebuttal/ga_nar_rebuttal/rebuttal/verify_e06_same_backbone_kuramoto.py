"""Independent vector and physics replay for Kuramoto same-backbone E06."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_same_backbone import ROOT, sha
from rebuttal.run_e06_same_backbone_kuramoto import (
    SEEDS, VARIANTS, arrays, model, random_projector, sources)


def verify(training: Path, evaluation: Path, output: Path, table: Path):
    manifest_path = ROOT / "configs/gypj_e06_same_backbone_kuramoto_locked_v1.json"
    holdout_lock = ROOT / "configs/gypj_e06_same_backbone_kuramoto_holdout_locked_v1.json"
    labels_path = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1/kuramoto64/labels.npz"
    summary_path = evaluation / "summary.json"
    manifest = json.loads(manifest_path.read_text())
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "E06_KURAMOTO_SAME_BACKBONE_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["training_manifest"] != sha(manifest_path) or
            summary["source_hashes"]["holdout_manifest"] != sha(holdout_lock) or
            summary["source_hashes"]["labels"] != sha(labels_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("Kuramoto evaluation sources changed")
    raw, _, _, _, projector = arrays()
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physical_system = make_system("kuramoto64")
    results = []
    for seed in SEEDS:
        original = model(seed, projector).backbone
        models = {"original": original}
        job, = (row for row in manifest["jobs"] if row["seed"] == seed)
        if job["sources"]["backbone"] != sha(sources(seed)["backbone"]):
            raise ValueError("original operator checkpoint changed")
        for variant in VARIANTS:
            folder = training / variant / str(seed)
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError("adapter checkpoint or metadata changed")
            chosen = projector if variant == "physics" else random_projector(projector, seed)
            candidate = model(seed, chosen)
            candidate.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"])
            if sum(p.numel() for p in candidate.parameters() if p.requires_grad) != job["adapter_parameters"]:
                raise ValueError("adapter parameter count changed")
            if not all(torch.equal(original.state_dict()[key].to(candidate.backbone.state_dict()[key]),
                                   candidate.backbone.state_dict()[key])
                       for key in original.state_dict()):
                raise ValueError("Kuramoto operator backbone differs")
            models[variant] = candidate
        for variant, candidate in models.items():
            candidate.double().eval()
            expected, = (row for row in summary["rows"]
                         if row["seed"] == seed and row["variant"] == variant)
            vector_path = evaluation / variant / str(seed) / "vectors.npz"
            if expected["vectors_sha256"] != sha(vector_path):
                raise ValueError("vector file changed")
            with np.load(vector_path, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            if prediction.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("Kuramoto vector shape changed")
            spots = (0, len(q)//2, len(q)-1)
            with torch.no_grad():
                replay = candidate(torch.as_tensor(x[list(spots)], dtype=torch.float64)).numpy()
            prediction_error = float(np.max(np.abs(replay - prediction[list(spots)])))
            physical_error = float(np.max(np.abs(state - prediction * raw["z_scale"] - raw["z_mean"])))
            residual_error = max(abs(float(np.linalg.norm(physical_system.residual(state[i], q[i])) /
                                           math.sqrt(physical_system.state_dimension)) - residual[i])
                                 for i in spots)
            mse = float(np.mean((prediction - y) ** 2))
            if (prediction_error > 2e-8 or physical_error > 1e-10 or residual_error > 1e-10 or
                    abs(mse - expected["standardized_test_mse"]) > 1e-12 or
                    abs(float(residual.mean()) - expected["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"Kuramoto replay failed: {variant}/{seed}")
            results.append({"seed": seed, "variant": variant,
                            "standardized_test_mse": mse,
                            "physical_residual_mean": float(residual.mean()),
                            "prediction_spot_max_abs_error": prediction_error,
                            "residual_spot_max_abs_error": residual_error,
                            "vectors_sha256": sha(vector_path)})
    if len(results) != 9:
        raise ValueError("Kuramoto paired matrix is incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    fields = ("seed", "variant", "standardized_test_mse", "physical_residual_mean", "vectors_sha256")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in results)
    report = {"status": "PASS_E06_KURAMOTO_SAME_BACKBONE_REPLAY",
              "jobs": len(results), "holdout_count": len(q),
              "max_prediction_spot_abs_error": max(r["prediction_spot_max_abs_error"] for r in results),
              "max_residual_spot_abs_error": max(r["residual_spot_max_abs_error"] for r in results),
              "same_backbone_and_equal_adapter_capacity": True,
              "test_or_holdout_used_for_selection": False,
              "paper_faithful_final_result": False,
              "geometry_gate_certified": False,
              "source_hashes": {"summary": sha(summary_path),
                                "manifest": sha(manifest_path),
                                "labels": sha(labels_path),
                                "per_seed_table": sha(table),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.training.resolve(), args.evaluation.resolve(),
                    args.out.resolve(), args.table.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "max_prediction_spot_abs_error")}, indent=2))


if __name__ == "__main__":
    main()
