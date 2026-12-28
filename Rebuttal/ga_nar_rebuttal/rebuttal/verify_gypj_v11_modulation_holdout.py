"""Replay the fresh IEEE alpha intervention from saved model and vectors."""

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
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_gypj_v11_modulation_holdout import (
    CONFIG, MANIFEST, check_lock, row_hashes, sha)


def verify(root: Path, output: Path, table: Path) -> dict:
    config, manifest, paths = check_lock(root)
    folder = root / config["output"]
    quality_path = folder / "label_quality.json"
    labels_path = folder / "labels.npz"
    evaluation_path = folder / "evaluation.json"
    quality = json.loads(quality_path.read_text())
    evaluation = json.loads(evaluation_path.read_text())
    if (quality["status"] != "GYPJ_V11_REAL_IEEE_LABELS_FROZEN_NOT_MODEL_EVALUATED" or
            evaluation["status"] != "GYPJ_V11_FRESH_IEEE_HOLDOUT_ALPHA_INTERVENTION_EVALUATED" or
            evaluation["source_hashes"]["quality"] != sha(quality_path) or
            evaluation["source_hashes"]["labels"] != sha(labels_path) or
            evaluation["source_hashes"]["manifest"] != sha(root / MANIFEST) or
            evaluation["source_hashes"]["code"] != sha(root / "rebuttal/run_gypj_v11_modulation_holdout.py") or
            evaluation["test_used_for_training_or_selection"] or
            evaluation["paper_faithful_result"] or
            quality["model_evaluation_started"]):
        raise ValueError("Fresh holdout artifact chain is incomplete")
    with np.load(paths["dataset"], allow_pickle=False) as data:
        old_q = data["q"]
        splits = {name: data[name].astype(int) for name in ("train", "val", "test")}
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(paths["geometry"], allow_pickle=False) as geometry:
        projector = geometry["projector"]
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    if (q.shape != (2000, 99) or z.shape != (2000, 181) or
            quality["source_hashes"]["labels"] != sha(labels_path)):
        raise ValueError("Fresh physical label file differs from locked source")
    keys = row_hashes(q)
    overlaps = {name: len(keys & row_hashes(old_q[indices]))
                for name, indices in splits.items()}
    for name in ("previous_holdout", "other_pool_0", "other_pool_1"):
        with np.load(paths[name], allow_pickle=False) as data:
            overlaps[name] = len(keys & row_hashes(data["q"]))
    if (len(keys) != len(q) or overlaps != quality["overlaps"] or
            any(overlaps.values())):
        raise ValueError("Fresh holdout input overlap or uniqueness check failed")
    system = make_system("ieee118_acpf")
    label_residual = np.asarray([
        np.linalg.norm(system.residual(state, parameter)) /
        math.sqrt(system.state_dimension)
        for state, parameter in zip(z, q)])
    if (abs(float(label_residual.max()) - quality["max_physical_label_residual"]) > 1e-12 or
            label_residual.max() > config["physical_label_residual_max"]):
        raise ValueError("Fresh physical labels do not replay")
    x = (q - q_mean) / q_scale
    target = (z[:, retained] - z_mean) / z_scale
    rows = []
    for seed in config["seeds"]:
        checkpoint = paths[f"checkpoint_{seed}"]
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.double().eval()
        for alpha in config["adapter_scales"]:
            saved, = (row for row in evaluation["rows"]
                      if row["seed"] == seed and row["adapter_scale"] == alpha)
            vectors = folder / str(seed) / ("alpha_on" if alpha else "alpha_zero") / "predictions.npz"
            if (saved["vectors_sha256"] != sha(vectors) or
                    saved["checkpoint_sha256"] != sha(checkpoint)):
                raise ValueError(f"Frozen vector or model hash differs: {seed}/{alpha}")
            with np.load(vectors, allow_pickle=False) as data:
                prediction = data["prediction_std"]
                physical = data["physical_prediction"]
                residual = data["residual_per_sample"]
            if (prediction.shape != target.shape or physical.shape != z.shape or
                    residual.shape != (len(q),) or not np.isfinite(prediction).all() or
                    not np.isfinite(residual).all()):
                raise ValueError(f"V11 prediction vectors malformed: {seed}/{alpha}")
            model.adapter_scale = alpha
            spots = (0, len(q) // 2, len(q) - 1)
            with torch.no_grad():
                replay = model(torch.as_tensor(x[list(spots)], dtype=torch.float64)).numpy()
            prediction_error = float(np.max(np.abs(replay - prediction[list(spots)])))
            physical_error = float(np.max(np.abs(physical[:, retained] -
                                                 (prediction * z_scale + z_mean))))
            residual_error = max(abs(float(np.linalg.norm(system.residual(physical[i], q[i])) /
                                               math.sqrt(system.state_dimension)) - residual[i])
                                 for i in spots)
            mse = float(np.mean((prediction - target) ** 2))
            residual_mean = float(np.mean(residual))
            if (prediction_error > 2e-8 or physical_error > 1e-10 or
                    residual_error > 1e-10 or abs(mse - saved["mse_std"]) > 1e-12 or
                    abs(residual_mean - saved["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"V11 metric or checkpoint replay failed: {seed}/{alpha}")
            rows.append({"seed": seed, "adapter_scale": alpha, "mse_std": mse,
                         "physical_residual_mean": residual_mean,
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors),
                         "prediction_spot_max_abs_error": prediction_error,
                         "residual_spot_max_abs_error": residual_error})
    paired = []
    for seed in config["seeds"]:
        off, = (row for row in rows if row["seed"] == seed and row["adapter_scale"] == 0)
        on, = (row for row in rows if row["seed"] == seed and row["adapter_scale"] == .01)
        paired.append({"seed": seed, "on_minus_off_mse": on["mse_std"] - off["mse_std"],
                       "on_minus_off_residual": (on["physical_residual_mean"] -
                                                 off["physical_residual_mean"])})
    on_rows = [row for row in rows if row["adapter_scale"] == .01]
    off_rows = [row for row in rows if row["adapter_scale"] == 0]
    report = {"status": "PASS_GYPJ_V11_FRESH_HOLDOUT_FIXED_WEIGHT_ALPHA_REPLAY",
              "jobs": len(rows), "holdout_count": len(q),
              "seeds": config["seeds"], "rows": rows, "paired": paired,
              "alpha_on_mse_mean": statistics.mean(row["mse_std"] for row in on_rows),
              "alpha_zero_mse_mean": statistics.mean(row["mse_std"] for row in off_rows),
              "alpha_on_residual_mean": statistics.mean(row["physical_residual_mean"] for row in on_rows),
              "alpha_zero_residual_mean": statistics.mean(row["physical_residual_mean"] for row in off_rows),
              "alpha_on_mse_wins": sum(row["on_minus_off_mse"] < 0 for row in paired),
              "alpha_on_residual_wins": sum(row["on_minus_off_residual"] < 0 for row in paired),
              "max_prediction_spot_error": max(row["prediction_spot_max_abs_error"] for row in rows),
              "max_residual_spot_error": max(row["residual_spot_max_abs_error"] for row in rows),
              "max_physical_label_residual": float(label_residual.max()),
              "exact_input_overlaps": overlaps,
              "fixed_weight_intervention_only": True,
              "test_used_for_training_or_selection": False,
              "geometry_gate_certified": False, "paper_faithful_result": False,
              "source_hashes": {"config": sha(root / CONFIG),
                                "manifest": sha(root / MANIFEST),
                                "labels": sha(labels_path),
                                "quality": sha(quality_path),
                                "evaluation": sha(evaluation_path),
                                "code": sha(Path(__file__))},
              "scope": "Independent replay of all six frozen alpha on/off predictions on a new split-disjoint real-solver holdout. This isolates the effect of the already trained modulation path, not a separately optimized architecture or certified geometry target."}
    table.parent.mkdir(parents=True, exist_ok=True)
    fields = ("seed", "adapter_scale", "mse_std", "physical_residual_mean",
              "checkpoint_sha256", "vectors_sha256")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)
    report["per_seed_csv_sha256"] = sha(table)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root.resolve(), args.out.resolve(), args.csv.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "holdout_count", "alpha_on_mse_mean",
                       "alpha_zero_mse_mean", "alpha_on_residual_mean",
                       "alpha_zero_residual_mean", "alpha_on_mse_wins",
                       "alpha_on_residual_wins")}, indent=2))


if __name__ == "__main__":
    main()
