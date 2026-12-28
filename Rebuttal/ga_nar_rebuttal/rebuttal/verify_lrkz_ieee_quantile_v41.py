"""Independently replay V41 four-arm IEEE vectors and physical residuals."""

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
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, BUDGET


VARIANTS = ["physics_true", "projector_random", "random_quantile_matched", "allocation_uniform"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_quantile_holdout_v41.json"
    labels_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_HOLDOUT_V41/labels.npz"
    labels_summary_path = labels_path.with_name("summary.json")
    eval_root = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_HOLDOUT_EVAL_V41"
    eval_summary_path = eval_root / "summary.json"
    config, label_summary, evaluated = (json.loads(path.read_text()) for path in
                                        (config_path, labels_summary_path, eval_summary_path))
    if (evaluated["status"] != "LRKZ_V41_FOUR_ARM_IEEE_NEW_HOLDOUT_EVALUATED" or
            evaluated["models"] != 72 or evaluated["activations"] != 6 or
            evaluated["seed_pairs"] != 54 or evaluated["variants"] != VARIANTS or
            evaluated["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["labels_summary"] != sha(labels_summary_path) or
            label_summary["source_hashes"]["labels"] != sha(labels_path) or
            label_summary["input_overlap_original"] or
            any(row["count"] for row in label_summary["prior_holdout_overlaps"].values()) or
            not label_summary["models_frozen_before_holdout_generation"] or
            evaluated["holdout_used_for_model_selection"]):
        raise ValueError("V41 source or complete four-arm coverage invalid")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z, label_residual_saved = (labels[key] for key in
                                       ("q", "z", "physical_residuals"))
    physics = make_system("ieee118_acpf")
    label_residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
    if (not np.allclose(label_residual, label_residual_saved, rtol=0, atol=1e-10) or
            label_residual.max() > config["physical_residual_max"]):
        raise ValueError("V41 physical labels do not replay")
    training = json.loads((root / config["reference_training_protocol"]).read_text())
    new_training = json.loads((root / config["new_training_protocol"]).read_text())
    if training["training"] != BUDGET or new_training["training"] != BUDGET:
        raise ValueError("V41 arm budgets are unequal")
    dataset_path = root / new_training["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        output_dim = data["z"].shape[1]
    y = ((z[:, retained] - z_mean) / z_scale).astype(np.float32)
    source_target_path = root / new_training["source_targets"]
    new_target_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    with np.load(source_target_path, allow_pickle=False) as targets:
        reference_projectors = targets["projectors"]
    with np.load(new_target_path, allow_pickle=False) as targets:
        new_projectors = targets["projectors"]
    if not np.array_equal(new_projectors, reference_projectors[1:]):
        raise ValueError("V41 matched random projector changed")
    records = {(row["activation"], row["variant"], row["seed"]): row
               for row in evaluated["rows"]}
    if len(records) != 72:
        raise ValueError("V41 duplicate model rows")
    reference_root = root / config["reference_model_source"]
    new_root = root / config["new_model_source"]
    torch.set_num_threads(4)
    checked = {}
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                key = (activation, variant, seed)
                row = records[key]
                if variant == "random_quantile_matched":
                    checkpoint_path = new_root / activation / str(seed) / "checkpoint.pt"
                    projector = new_projectors[seed]
                else:
                    checkpoint_path = reference_root / activation / variant / str(seed) / "checkpoint.pt"
                    projector = reference_projectors[seed + 1 if variant == "projector_random" else 0]
                vectors_path = eval_root / activation / variant / str(seed) / "predictions.npz"
                if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                        row["vectors_sha256"] != sha(vectors_path) or
                        row["labels_sha256"] != sha(labels_path)):
                    raise ValueError(f"V41 model or prediction vector changed: {key}")
                with np.load(vectors_path, allow_pickle=False) as vectors:
                    pred, pi_pred, physical, residual_saved = (vectors[name] for name in
                        ("prediction_std", "pi_predicted", "physical_prediction", "physical_residuals"))
                expected_physical = np.empty_like(physical)
                expected_physical[:, retained] = pred * z_scale + z_mean
                expected_physical[:, removed] = fixed
                residual = np.asarray([
                    np.linalg.norm(physics.residual(state, parameter)) /
                    math.sqrt(physics.state_dimension) for state, parameter in zip(physical, q)])
                mse = float(np.mean((pred - y) ** 2))
                pi_sd = float(pi_pred[:, 0].std(ddof=1))
                if (not np.allclose(physical, expected_physical, rtol=0, atol=1e-10) or
                        not np.allclose(residual, residual_saved, rtol=0, atol=1e-10) or
                        abs(mse - row["mse_std"]) > 1e-10 or
                        abs(float(residual.mean()) - row["residual_mean"]) > 1e-10 or
                        abs(pi_sd - row["pi_prediction_dominant_sd"]) > 1e-10):
                    raise ValueError(f"V41 vectors and reported metrics differ: {key}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(q.shape[1], output_dim, projector, activation,
                                          adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                x = torch.from_numpy(((q[:16] - q_mean) / q_scale).astype(np.float32)).double()
                with torch.no_grad():
                    replay, aux = model(x, return_aux=True)
                if (not np.allclose(replay.numpy(), pred[:16], rtol=0, atol=1e-10) or
                        not np.allclose(aux["pi"].numpy(), pi_pred[:16], rtol=0, atol=1e-10)):
                    raise ValueError(f"V41 checkpoint forward does not replay: {key}")
                checked[key] = (mse, float(residual.mean()), pi_sd)
    comparisons = {}
    for variant in VARIANTS[1:]:
        part = [row for row in evaluated["paired"] if row["comparator"] == variant]
        if len(part) != 18:
            raise ValueError(f"V41 paired coverage incomplete: {variant}")
        for row in part:
            physical = checked[(row["activation"], "physics_true", row["seed"])]
            control = checked[(row["activation"], variant, row["seed"])]
            if (abs(control[0] - physical[0] - row["control_minus_physical_mse"]) > 1e-10 or
                    abs(control[1] - physical[1] - row["control_minus_physical_residual"]) > 1e-10):
                raise ValueError(f"V41 paired effects do not replay: {variant}")
        comparisons[variant] = {
            "physical_mse_seed_wins": sum(row["control_minus_physical_mse"] > 0 for row in part),
            "physical_residual_seed_wins": sum(row["control_minus_physical_residual"] > 0 for row in part),
            "physical_mse_mean_cell_wins": sum(sum(row["control_minus_physical_mse"] for row in part
                                                   if row["activation"] == activation) > 0
                                               for activation in ACTIVATIONS),
            "physical_residual_mean_cell_wins": sum(sum(row["control_minus_physical_residual"] for row in part
                                                        if row["activation"] == activation) > 0
                                                    for activation in ACTIVATIONS),
            "seed_pairs": len(part), "cells": len(ACTIVATIONS),
        }
    return {"status": "PASS_LRKZ_V41_72_FOUR_ARM_IEEE_VECTOR_REPLAY",
            "models": len(checked), "activations": len(ACTIVATIONS),
            "comparisons": comparisons,
            "holdout_used_for_model_selection": False,
            "original_appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "labels_summary": sha(labels_summary_path),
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
