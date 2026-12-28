"""Independently replay V54 Kuramoto labels, vectors, and paired effects."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.build_lrkz_kuramoto_revised_targets_v53 import sha
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_kuramoto_revised_v53 import ACTIVATIONS, VARIANTS, BUDGET


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_kuramoto_revised_holdout_v54.json"
    training_path = root / "configs/lrkz_kuramoto_revised_controls_v53.json"
    label_root = root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_HOLDOUT_V54"
    label_path, label_summary_path = label_root / "labels.npz", label_root / "summary.json"
    target_path = root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_TARGETS_V53/targets.npz"
    eval_root = root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_EVAL_V54"
    evaluation_path = eval_root / "summary.json"
    config, training, label_summary, report = (
        json.loads(path.read_text()) for path in
        (config_path, training_path, label_summary_path, evaluation_path))
    correction_path = root / config["sampler_correction_audit"]
    correction = json.loads(correction_path.read_text())
    if (report["status"] != "LRKZ_V54_KURAMOTO_RANK1_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED" or
            report["models"] != 54 or report["settings"] != 6 or
            report["paired_rows"] != 36 or
            report["source_hashes"]["config"] != sha(config_path) or
            report["source_hashes"]["train_config"] != sha(training_path) or
            report["source_hashes"]["labels"] != sha(label_path) or
            report["source_hashes"]["labels_summary"] != sha(label_summary_path) or
            report["source_hashes"]["targets"] != sha(target_path) or
            label_summary["source_hashes"]["labels"] != sha(label_path) or
            label_summary["source_hashes"]["sampler_correction_audit"] != sha(correction_path) or
            correction["status"] != "V54_PRE_EVALUATION_SAMPLER_CORRECTION" or
            correction["invalid_attempt_bad_physical_labels"] != 1000 or
            correction["invalid_attempt_output_saved"] or
            correction["model_evaluation_started"] or
            not label_summary["models_frozen_before_holdout_generation"] or
            label_summary["model_evaluation_started"] or
            report["model_selection_used_holdout"] or
            report["original_appendix_j_certified"] or
            training["activations"] != ACTIVATIONS or training["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2]):
        raise ValueError("V54 source or coverage invalid")
    dataset_path = (workspace / training["source_release"] / "data_store/processed" /
                    "kuramoto64/dataset.npz")
    if report["source_hashes"]["dataset"] != sha(dataset_path):
        raise ValueError("V54 supervised source changed")
    with np.load(dataset_path, allow_pickle=False) as source:
        q_mean, q_scale, z_mean, z_scale = (source[key] for key in
                                            ("q_mean", "q_scale", "z_mean", "z_scale"))
        source_rows = {row.tobytes() for row in np.ascontiguousarray(source["q"])}
    with np.load(label_path, allow_pickle=False) as labels:
        q, z, label_residual = (labels[key] for key in
                                ("q", "z", "physical_residuals"))
    with np.load(target_path, allow_pickle=False) as targets:
        projectors = targets["projectors"]
    if (q.shape != (1000, 63) or
            len({row.tobytes() for row in np.ascontiguousarray(q)}) != 1000 or
            any(row.tobytes() in source_rows for row in np.ascontiguousarray(q))):
        raise ValueError("V54 independent holdout invalid")
    physics = make_system("kuramoto64")
    replay_labels = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
    if (not np.allclose(replay_labels, label_residual, rtol=0, atol=1e-12) or
            replay_labels.max() > config["physical_residual_max"]):
        raise ValueError("V54 solver labels fail physical replay")
    records = {(row["activation"], row["variant"], row["seed"]): row
               for row in report["rows"]}
    if len(records) != 54:
        raise ValueError("V54 duplicate or missing model rows")
    target = ((z - z_mean) / z_scale).astype(np.float32)
    x = ((q[:16] - q_mean) / q_scale).astype(np.float32)
    torch.set_num_threads(4)
    checked = {}
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                key = activation, variant, seed
                row = records[key]
                model_folder = root / config["model_source"] / activation / variant / str(seed)
                checkpoint_path, metric_path = (model_folder / "checkpoint.pt",
                                                model_folder / "metrics.json")
                vector_path = eval_root / activation / variant / str(seed) / "predictions.npz"
                if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                        row["training_metrics_sha256"] != sha(metric_path) or
                        row["labels_sha256"] != sha(label_path) or
                        row["prediction_vectors_sha256"] != sha(vector_path)):
                    raise ValueError(f"V54 source hash mismatch: {key}")
                with np.load(vector_path, allow_pickle=False) as vectors:
                    pred, physical, saved_residual = (vectors[name] for name in
                        ("prediction_std", "physical_prediction", "physical_residuals"))
                expected_physical = pred * z_scale + z_mean
                replay_residual = np.asarray([
                    np.linalg.norm(physics.residual(state, parameter)) /
                    math.sqrt(physics.state_dimension)
                    for state, parameter in zip(physical, q)])
                mse = float(np.mean((pred - target) ** 2))
                nrmse = float(np.sqrt(np.sum((pred - target) ** 2) /
                                       np.sum((target - target.mean(0, keepdims=True)) ** 2)))
                if (not np.allclose(physical, expected_physical, rtol=0, atol=1e-10) or
                        not np.allclose(saved_residual, replay_residual, rtol=0, atol=1e-10) or
                        abs(mse - row["mse_std"]) > 1e-10 or
                        abs(nrmse - row["nrmse_std"]) > 1e-10 or
                        abs(float(replay_residual.mean()) - row["residual_mean"]) > 1e-10):
                    raise ValueError(f"V54 metric mismatch: {key}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                projector = projectors[seed + 1 if variant == "projector_random" else 0]
                model = PaperFaithfulGANR(63, 63, projector, activation,
                                          adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    replay = model(torch.from_numpy(x).double()).numpy()
                if not np.allclose(replay, pred[:16], rtol=0, atol=1e-10):
                    raise ValueError(f"V54 checkpoint output mismatch: {key}")
                checked[key] = row
    if len(report["paired"]) != 36:
        raise ValueError("V54 paired coverage incomplete")
    comparisons = {}
    for comparator in VARIANTS[1:]:
        pairs = [row for row in report["paired"] if row["comparator"] == comparator]
        if len(pairs) != 18:
            raise ValueError("V54 comparator coverage incomplete")
        for pair in pairs:
            activation, seed = pair["activation"], pair["seed"]
            control, physical = (checked[(activation, arm, seed)] for arm in
                                 (comparator, "physics_true"))
            if (abs(control["mse_std"] - physical["mse_std"] -
                    pair["control_minus_physical_mse"]) > 1e-10 or
                    abs(control["residual_mean"] - physical["residual_mean"] -
                        pair["control_minus_physical_residual"]) > 1e-10):
                raise ValueError("V54 paired effect mismatch")
        comparisons[comparator] = {
            "physical_mse_seed_wins": sum(p["control_minus_physical_mse"] > 0 for p in pairs),
            "physical_residual_seed_wins": sum(
                p["control_minus_physical_residual"] > 0 for p in pairs),
            "physical_mse_mean_cell_wins": sum(
                sum(p["control_minus_physical_mse"] for p in pairs if
                    p["activation"] == activation) > 0 for activation in ACTIVATIONS),
            "physical_residual_mean_cell_wins": sum(
                sum(p["control_minus_physical_residual"] for p in pairs if
                    p["activation"] == activation) > 0 for activation in ACTIVATIONS),
            "seed_pairs": len(pairs), "cells": 6,
        }
    return {"status": "PASS_LRKZ_V54_KURAMOTO_RANK1_54_CHECKPOINT_VECTOR_REPLAY",
            "models": len(checked), "settings": 6,
            "comparisons": comparisons,
            "max_label_residual": float(replay_labels.max()),
            "model_selection_used_holdout": False,
            "revised_source_numeric_gate_pass": True,
            "original_appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "training": sha(training_path),
                              "labels": sha(label_path), "evaluation": sha(evaluation_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]},
                     indent=2))


if __name__ == "__main__":
    main()
