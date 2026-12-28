"""Recompute all V37 residual vectors and replay frozen scale-0.1 models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS, BUDGET, V34_BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_modulation_holdout_v37.json"
    train_config_path = root / "configs/lrkz_ieee_modulation_scale_v36.json"
    labels_path = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_V37/labels.npz"
    labels_summary_path = labels_path.with_name("summary.json")
    eval_root = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_EVAL_V37"
    eval_summary_path = eval_root / "summary.json"
    config, training, labels_summary, evaluated = (json.loads(path.read_text()) for path in
        (config_path, train_config_path, labels_summary_path, eval_summary_path))
    source_training = json.loads((root / training["source_training_protocol"]).read_text())
    if (training["training"] != BUDGET or source_training["training"] != V34_BUDGET or
            evaluated["status"] != "LRKZ_V37_SCALE_POINT_ONE_IEEE_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED" or
            evaluated["models"] != 54 or evaluated["activations"] != 6 or
            evaluated["seed_pairs"] != 36 or
            evaluated["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["labels_summary"] != sha(labels_summary_path) or
            labels_summary["source_hashes"]["labels"] != sha(labels_path) or
            labels_summary["input_overlap_original"] or
            any(item["count"] for item in labels_summary["prior_holdout_overlaps"].values()) or
            not labels_summary["models_frozen_before_holdout_generation"] or
            evaluated["holdout_used_for_model_selection"] or
            evaluated["original_appendix_j_certified"]):
        raise ValueError("V37 source, scale-only change or split invalid")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z, label_residual_saved = (labels[key] for key in
                                       ("q", "z", "physical_residuals"))
    physics = make_system("ieee118_acpf")
    label_residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
    if (not np.allclose(label_residual, label_residual_saved, rtol=0, atol=1e-10) or
            label_residual.max() > config["physical_residual_max"]):
        raise ValueError("V37 physical labels do not replay")
    dataset_path = root / training["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    target = ((z[:, retained] - z_mean) / z_scale).astype(np.float32)
    target_path = root / training["source_targets"]
    with np.load(target_path, allow_pickle=False) as targets:
        projectors = targets["projectors"]
    model_root = root / config["model_source"]
    records = {(row["activation"], row["variant"], row["seed"]): row
               for row in evaluated["rows"]}
    if len(records) != 54:
        raise ValueError("V37 duplicate or missing model rows")
    torch.set_num_threads(4)
    checked = {}
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in training["seeds"]:
                key = (activation, variant, seed)
                row = records[key]
                vectors_path = eval_root / activation / variant / str(seed) / "predictions.npz"
                checkpoint_path = model_root / activation / variant / str(seed) / "checkpoint.pt"
                if (row["prediction_vectors_sha256"] != sha(vectors_path) or
                        row["checkpoint_sha256"] != sha(checkpoint_path) or
                        row["labels_sha256"] != sha(labels_path)):
                    raise ValueError(f"V37 model or vector hash changed: {key}")
                with np.load(vectors_path, allow_pickle=False) as vectors:
                    pred, physical, residual_saved = (vectors[name] for name in
                        ("prediction_std", "physical_prediction", "physical_residuals"))
                expected_physical = np.empty_like(physical)
                expected_physical[:, retained] = pred * z_scale + z_mean
                expected_physical[:, removed] = fixed
                residual = np.asarray([
                    np.linalg.norm(physics.residual(state, parameter)) /
                    math.sqrt(physics.state_dimension) for state, parameter in zip(physical, q)])
                mse = float(np.mean((pred - target) ** 2))
                nrmse = float(np.sqrt(np.sum((pred - target) ** 2) /
                                       np.sum((target - target.mean(axis=0, keepdims=True)) ** 2)))
                if (not np.allclose(physical, expected_physical, rtol=0, atol=1e-10) or
                        not np.allclose(residual, residual_saved, rtol=0, atol=1e-10) or
                        abs(mse - row["mse_std"]) > 1e-10 or
                        abs(nrmse - row["nrmse_std"]) > 1e-10 or
                        abs(float(residual.mean()) - row["residual_mean"]) > 1e-10):
                    raise ValueError(f"V37 metrics do not replay: {key}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                index = seed + 1 if variant == "projector_random" else 0
                model = PaperFaithfulGANR(q.shape[1], target.shape[1], projectors[index],
                                          activation, adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                x = ((q[:16] - q_mean) / q_scale).astype(np.float32)
                with torch.no_grad():
                    replay = model(torch.from_numpy(x).double()).numpy()
                if not np.allclose(replay, pred[:16], rtol=0, atol=1e-10):
                    raise ValueError(f"V37 checkpoint forward replay failed: {key}")
                checked[key] = (mse, float(residual.mean()))
    comparisons = {}
    for variant in ("projector_random", "allocation_uniform"):
        paired = [row for row in evaluated["paired"] if row["comparator"] == variant]
        if len(paired) != 18:
            raise ValueError("V37 paired seed coverage incomplete")
        for row in paired:
            physical = checked[(row["activation"], "physics_true", row["seed"])]
            control = checked[(row["activation"], variant, row["seed"])]
            if (abs(control[0] - physical[0] - row["control_minus_physical_mse"]) > 1e-10 or
                    abs(control[1] - physical[1] - row["control_minus_physical_residual"]) > 1e-10):
                raise ValueError("V37 paired effects do not replay")
        comparisons[variant] = {
            "physical_mse_seed_wins": sum(row["control_minus_physical_mse"] > 0 for row in paired),
            "physical_residual_seed_wins": sum(row["control_minus_physical_residual"] > 0 for row in paired),
            "physical_mse_mean_cell_wins": sum(sum(row["control_minus_physical_mse"] for row in paired
                                                   if row["activation"] == activation) > 0
                                               for activation in ACTIVATIONS),
            "physical_residual_mean_cell_wins": sum(sum(row["control_minus_physical_residual"] for row in paired
                                                        if row["activation"] == activation) > 0
                                                    for activation in ACTIVATIONS),
            "seed_pairs": len(paired), "cells": len(ACTIVATIONS),
        }
    return {"status": "PASS_LRKZ_V37_54_SCALE_POINT_ONE_IEEE_VECTOR_REPLAY",
            "models": len(checked), "activations": len(ACTIVATIONS),
            "comparisons": comparisons,
            "holdout_used_for_model_selection": False,
            "revised_source_gate_pass": True,
            "original_appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "training_config": sha(train_config_path),
                              "labels_summary": sha(labels_summary_path),
                              "evaluation_summary": sha(eval_summary_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
