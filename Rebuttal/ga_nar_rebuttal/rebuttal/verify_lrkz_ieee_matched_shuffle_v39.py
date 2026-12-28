"""Replay V39 matched frozen interventions and their difference-in-differences."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS, BUDGET


MODES = ["natural", "pi_shuffled", "rho_pi_shuffled"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fixed_derangement(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    for _ in range(100):
        result = rng.permutation(count)
        if np.all(result != np.arange(count)):
            return result
    raise ValueError("fixed-seed V39 derangement not found")


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_matched_shuffle_v39.json"
    labels_path = root / "rebuttal_runs/LRKZ_IEEE_MATCHED_HOLDOUT_V39/labels.npz"
    labels_summary_path = labels_path.with_name("summary.json")
    eval_root = root / "rebuttal_runs/LRKZ_IEEE_MATCHED_EVAL_V39"
    eval_summary_path = eval_root / "summary.json"
    config, labels_summary, evaluated = (json.loads(path.read_text()) for path in
        (config_path, labels_summary_path, eval_summary_path))
    if (config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["modes"] != MODES or
            evaluated["status"] != "LRKZ_V39_MATCHED_ARM_DESCRIPTOR_SHUFFLE_EVALUATED" or
            evaluated["models"] != 54 or evaluated["modes"] != MODES or
            evaluated["holdout_count"] != 1000 or
            evaluated["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["labels_summary"] != sha(labels_summary_path) or
            labels_summary["source_hashes"]["labels"] != sha(labels_path) or
            labels_summary["input_overlap_original"] or
            any(item["count"] for item in labels_summary["prior_holdout_overlaps"].values()) or
            not labels_summary["models_frozen_before_holdout_generation"] or
            not evaluated["model_weights_and_projector_fixed_within_each_arm"] or
            not evaluated["beta_natural_in_all_modes"] or evaluated["holdout_used_for_selection"]):
        raise ValueError("V39 source, split or complete arm coverage invalid")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z, label_residual_saved = (labels[key] for key in
                                       ("q", "z", "physical_residuals"))
    physics = make_system("ieee118_acpf")
    label_residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
    if (not np.allclose(label_residual, label_residual_saved, rtol=0, atol=1e-10) or
            label_residual.max() > config["physical_residual_max"]):
        raise ValueError("V39 solver labels do not replay")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        output_dim = data["z"].shape[1]
    y = ((z[:, retained] - z_mean) / z_scale).astype(np.float32)
    x = torch.from_numpy(((q - q_mean) / q_scale).astype(np.float32)).double()
    with np.load(root / config["source_targets"], allow_pickle=False) as targets:
        projectors = targets["projectors"]
    model_root = root / config["source_models"]
    records = {(row["activation"], row["variant"], row["seed"]): row
               for row in evaluated["rows"]}
    if len(records) != 54:
        raise ValueError("V39 duplicate or missing model rows")
    torch.set_num_threads(4)
    checked = {}
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                key = (activation, variant, seed)
                row = records[key]
                checkpoint_path = model_root / activation / variant / str(seed) / "checkpoint.pt"
                vectors_path = eval_root / activation / variant / str(seed) / "interventions.npz"
                if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                        row["vectors_sha256"] != sha(vectors_path) or
                        row["labels_sha256"] != sha(labels_path)):
                    raise ValueError(f"V39 model or vectors changed: {key}")
                with np.load(vectors_path, allow_pickle=False) as vectors:
                    saved = {name: vectors[name] for name in vectors.files}
                permutation = fixed_derangement(len(q), config["shuffle_seed_by_model_seed"][seed])
                if (not np.array_equal(saved["permutation"], permutation) or
                        row["permutation_sha256"] != hashlib.sha256(permutation.tobytes()).hexdigest()):
                    raise ValueError(f"V39 permutation not fixed: {key}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                index = seed + 1 if variant == "projector_random" else 0
                model = PaperFaithfulGANR(q.shape[1], output_dim, projectors[index],
                                          activation, adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                perm_tensor = torch.from_numpy(permutation)
                with torch.no_grad():
                    natural, aux = model(x, return_aux=True)
                    replay = {
                        "natural": natural.numpy(),
                        "pi_shuffled": model(x, controls={"pi": aux["pi"][perm_tensor]}).numpy(),
                        "rho_pi_shuffled": model(x, controls={"rho": aux["rho"][perm_tensor],
                                                               "pi": aux["pi"][perm_tensor]}).numpy(),
                    }
                if (not np.allclose(saved["rho_predicted"], aux["rho"].numpy(), rtol=0, atol=1e-10) or
                        not np.allclose(saved["pi_predicted"], aux["pi"].numpy(), rtol=0, atol=1e-10)):
                    raise ValueError(f"V39 predicted controls do not replay: {key}")
                values = {}
                for mode in MODES:
                    pred = saved[f"{mode}_prediction_std"]
                    if not np.allclose(pred, replay[mode], rtol=0, atol=1e-10):
                        raise ValueError(f"V39 forward replay failed: {key}/{mode}")
                    physical = np.empty((len(q), len(retained) + len(removed)))
                    physical[:, retained] = pred * z_scale + z_mean
                    physical[:, removed] = fixed
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension) for state, parameter in zip(physical, q)])
                    mse = float(np.mean((pred - y) ** 2))
                    if (not np.allclose(residual, saved[f"{mode}_physical_residuals"], rtol=0, atol=1e-10) or
                            abs(mse - row["values"][mode]["mse_std"]) > 1e-10 or
                            abs(float(residual.mean()) - row["values"][mode]["residual_mean"]) > 1e-10):
                        raise ValueError(f"V39 metric replay failed: {key}/{mode}")
                    values[mode] = (mse, float(residual.mean()))
                for mode in MODES[1:]:
                    expected_residual = 100 * (values[mode][1] - values["natural"][1]) / values["natural"][1]
                    expected_mse = 100 * (values[mode][0] - values["natural"][0]) / values["natural"][0]
                    if (abs(expected_residual - row["values"][mode]["residual_penalty_pct"]) > 1e-9 or
                            abs(expected_mse - row["values"][mode]["mse_penalty_pct"]) > 1e-9):
                        raise ValueError(f"V39 penalty percentage failed: {key}/{mode}")
                checked[key] = values
    lookup = {(row["activation"], row["variant"], row["seed"]): row for row in evaluated["rows"]}
    interactions = {}
    for mode in MODES[1:]:
        for comparator in ("projector_random", "allocation_uniform"):
            part = [row for row in evaluated["interactions"] if
                    row["mode"] == mode and row["comparator_arm"] == comparator]
            if len(part) != 18:
                raise ValueError("V39 interaction coverage incomplete")
            for row in part:
                physical = lookup[(row["activation"], "physics_true", row["seed"])]
                control = lookup[(row["activation"], comparator, row["seed"])]
                difference = (physical["values"][mode]["residual_penalty_pct"] -
                              control["values"][mode]["residual_penalty_pct"])
                if abs(difference - row["physical_minus_control_residual_penalty_pct"]) > 1e-9:
                    raise ValueError("V39 interaction does not replay")
            interactions[f"{mode}_vs_{comparator}"] = {
                "physical_penalty_seed_wins": sum(row["physical_minus_control_residual_penalty_pct"] > 0 for row in part),
                "physical_penalty_mean_cell_wins": sum(sum(row["physical_minus_control_residual_penalty_pct"]
                                                         for row in part if row["activation"] == activation) > 0
                                                     for activation in ACTIVATIONS),
                "mean_difference_pct_points": statistics.mean(
                    row["physical_minus_control_residual_penalty_pct"] for row in part),
                "seed_pairs": len(part), "cells": len(ACTIVATIONS),
            }
    return {"status": "PASS_LRKZ_V39_54_MATCHED_ARM_SHUFFLE_VECTOR_REPLAY",
            "models": len(checked), "modes": MODES, "interactions": interactions,
            "model_weights_and_projector_fixed_within_each_arm": True,
            "holdout_used_for_selection": False,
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
    print(json.dumps({"status": result["status"], "interactions": result["interactions"]}, indent=2))


if __name__ == "__main__":
    main()
