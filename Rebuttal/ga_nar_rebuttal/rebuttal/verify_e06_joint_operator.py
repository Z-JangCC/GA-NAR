"""Independent checkpoint, vector and physical-residual replay for E06 joint runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import (
    ROOT, MODES, SEEDS, SYSTEMS, make_network, sha, system_arrays)


def verify(system: str, manifest_path: Path, training: Path,
           evaluation: Path, output: Path, table: Path):
    manifest = json.loads(manifest_path.read_text())
    validation_path = ROOT / "audits" / f"gypj_e06_joint_{'ieee' if system == 'ieee118_acpf' else 'kuramoto' if system == 'kuramoto64' else 'heat'}_training_verification_v1.json"
    validation = json.loads(validation_path.read_text())
    summary_path = evaluation / "summary.json"
    summary = json.loads(summary_path.read_text())
    labels_path = ROOT / "rebuttal_runs/E06_GYPJ_JOINT_HOLDOUT_V1" / system / "labels.npz"
    quality_path = labels_path.with_name("label_quality.json")
    quality = json.loads(quality_path.read_text())
    if (manifest["status"] != "LOCKED_E06_JOINT_SAME_BACKBONE_OPERATOR_MATRIX" or
            validation["status"] != "PASS_E06_JOINT_OPERATOR_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            summary["status"] != "E06_JOINT_OPERATOR_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["training_lock"] != sha(manifest_path) or
            summary["source_hashes"]["labels"] != sha(labels_path) or
            summary["source_hashes"]["label_quality"] != sha(quality_path) or
            quality["model_evaluation_started"] or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("joint training or evaluation evidence changed")
    raw, _, _, _, projector, _, _, _ = system_arrays(system)
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    if system == "ieee118_acpf":
        retained = raw["retained_output_indices"].astype(int)
        target = z[:, retained]
    else:
        retained = np.arange(z.shape[1])
        target = z
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (target - raw["z_mean"]) / raw["z_scale"]
    physical_system = make_system(system)
    rows = []
    for seed in SEEDS:
        source_job, = (job for job in manifest["jobs"]
                       if job["system"] == system and job["seed"] == seed)
        for mode in MODES:
            folder = training / system / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            training_metrics_path = folder / "metrics.json"
            training_metrics = json.loads(training_metrics_path.read_text())
            saved, = (row for row in summary["rows"]
                      if row["mode"] == mode and row["seed"] == seed)
            if (training_metrics["checkpoint_sha256"] != sha(checkpoint) or
                    saved["checkpoint_sha256"] != sha(checkpoint) or
                    training_metrics["initial_backbone_state_sha256"] != source_job["initial_backbone_state_sha256"] or
                    training_metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"joint checkpoint changed: {system}/{mode}/{seed}")
            network = make_network(system, mode, seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                               weights_only=False)["state_dict"], strict=True)
            count = sum(p.numel() * (2 if p.is_complex() else 1)
                        for p in network.parameters() if p.requires_grad)
            if count != saved["trainable_parameters"]:
                raise ValueError("trainable capacity changed")
            network.double().eval()
            vectors_path = evaluation / mode / str(seed) / "vectors.npz"
            if saved["vectors_sha256"] != sha(vectors_path):
                raise ValueError("saved prediction vectors changed")
            with np.load(vectors_path, allow_pickle=False) as vectors:
                pred = vectors["prediction_std"]
                state = vectors["physical_prediction"]
                residual = vectors["residual_per_sample"]
            if (pred.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),)
                    or not np.isfinite(pred).all() or not np.isfinite(residual).all()):
                raise ValueError("joint vector shape or finiteness changed")
            spots = (0, len(q) // 2, len(q) - 1)
            with torch.no_grad():
                replay = network(torch.as_tensor(x[list(spots)], dtype=torch.float64)).numpy()
            prediction_error = float(np.max(np.abs(replay - pred[list(spots)])))
            transform_error = float(np.max(np.abs(state[:, retained] -
                                                  (pred * raw["z_scale"] + raw["z_mean"]))))
            residual_error = max(abs(float(np.linalg.norm(physical_system.residual(state[i], q[i])) /
                                           math.sqrt(physical_system.state_dimension)) - residual[i])
                                 for i in spots)
            mse = float(np.mean((pred - y) ** 2))
            residual_mean = float(np.mean(residual))
            if (prediction_error > 2e-8 or transform_error > 1e-10 or
                    residual_error > 1e-10 or
                    abs(mse - saved["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - saved["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"joint model/metric replay failed: {system}/{mode}/{seed}")
            rows.append({"system": system, "seed": seed, "mode": mode,
                         "standardized_mse": mse, "physical_residual_mean": residual_mean,
                         "trainable_parameters": count,
                         "prediction_spot_max_abs_error": prediction_error,
                         "residual_spot_max_abs_error": residual_error,
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors_path)})
    if len(rows) != 9:
        raise ValueError("joint matrix is incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    columns = ("system", "seed", "mode", "standardized_mse",
               "physical_residual_mean", "trainable_parameters",
               "checkpoint_sha256", "vectors_sha256")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    result = {"status": "PASS_E06_JOINT_OPERATOR_HOLDOUT_CHECKPOINT_REPLAY",
              "system": system, "jobs": len(rows), "holdout_count": len(q),
              "max_prediction_spot_abs_error": max(row["prediction_spot_max_abs_error"] for row in rows),
              "max_residual_spot_abs_error": max(row["residual_spot_max_abs_error"] for row in rows),
              "initial_backbone_paired": True,
              "physical_generic_capacity_equal": True,
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "source_hashes": {"training_lock": sha(manifest_path),
                                "validation_audit": sha(validation_path),
                                "evaluation": sha(summary_path),
                                "labels": sha(labels_path),
                                "per_seed_table": sha(table),
                                "verifier": sha(Path(__file__))}}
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
                      ("status", "system", "jobs", "max_prediction_spot_abs_error")}, indent=2))


if __name__ == "__main__":
    main()
