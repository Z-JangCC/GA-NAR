"""Independently replay frozen V38 controls, predictions and residuals."""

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


MODES = ["natural", "pi_uniform", "pi_shuffled", "rho_pi_shuffled"]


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
    raise ValueError("fixed-seed V38 derangement not found")


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_frozen_descriptor_intervention_v38.json"
    labels_path = root / "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_HOLDOUT_V38/labels.npz"
    labels_summary_path = labels_path.with_name("summary.json")
    eval_root = root / "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_EVAL_V38"
    eval_summary_path = eval_root / "summary.json"
    config, labels_summary, evaluated = (json.loads(path.read_text()) for path in
        (config_path, labels_summary_path, eval_summary_path))
    if (config["activations"] != ACTIVATIONS or config["seeds"] != [0, 1, 2] or
            config["modes"] != MODES or
            evaluated["status"] != "LRKZ_V38_FROZEN_IEEE_DESCRIPTOR_INTERVENTIONS_EVALUATED" or
            evaluated["models"] != 18 or evaluated["modes"] != MODES or
            evaluated["holdout_count"] != 1000 or
            evaluated["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["labels_summary"] != sha(labels_summary_path) or
            labels_summary["source_hashes"]["labels"] != sha(labels_path) or
            labels_summary["input_overlap_original"] or
            any(item["count"] for item in labels_summary["prior_holdout_overlaps"].values()) or
            not labels_summary["models_frozen_before_holdout_generation"] or
            not evaluated["model_weights_and_projector_fixed"] or
            not evaluated["beta_natural_in_all_modes"] or
            evaluated["holdout_used_for_selection"]):
        raise ValueError("V38 source, split or intervention coverage invalid")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z, label_residual_saved = (labels[key] for key in
                                       ("q", "z", "physical_residuals"))
    physics = make_system("ieee118_acpf")
    label_residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
    if (not np.allclose(label_residual, label_residual_saved, rtol=0, atol=1e-10) or
            label_residual.max() > config["physical_residual_max"]):
        raise ValueError("V38 solver labels do not replay")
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
        projector = targets["projectors"][0]
    model_root = root / config["source_models"]
    records = {(row["activation"], row["seed"]): row for row in evaluated["rows"]}
    if len(records) != 18:
        raise ValueError("V38 duplicate or missing model rows")
    torch.set_num_threads(4)
    checked = {}
    for activation in ACTIVATIONS:
        for seed in config["seeds"]:
            key = (activation, seed)
            row = records[key]
            checkpoint_path = model_root / activation / "physics_true" / str(seed) / "checkpoint.pt"
            vectors_path = eval_root / activation / str(seed) / "interventions.npz"
            if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                    row["vectors_sha256"] != sha(vectors_path) or
                    row["labels_sha256"] != sha(labels_path)):
                raise ValueError(f"V38 checkpoint or vectors changed: {key}")
            with np.load(vectors_path, allow_pickle=False) as vectors:
                saved = {name: vectors[name] for name in vectors.files}
            permutation = fixed_derangement(len(q), config["shuffle_seed_by_model_seed"][seed])
            if (not np.array_equal(saved["permutation"], permutation) or
                    row["permutation_sha256"] != hashlib.sha256(permutation.tobytes()).hexdigest()):
                raise ValueError(f"V38 permutation not fixed or disjoint: {key}")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = PaperFaithfulGANR(q.shape[1], output_dim, projector, activation,
                                      adapter_scale=BUDGET["adapter_scale"])
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            perm_tensor = torch.from_numpy(permutation)
            with torch.no_grad():
                natural, aux = model(x, return_aux=True)
                replay = {
                    "natural": natural.numpy(),
                    "pi_uniform": model(x, controls={"pi": torch.full_like(aux["pi"], .5)}).numpy(),
                    "pi_shuffled": model(x, controls={"pi": aux["pi"][perm_tensor]}).numpy(),
                    "rho_pi_shuffled": model(x, controls={"rho": aux["rho"][perm_tensor],
                                                           "pi": aux["pi"][perm_tensor]}).numpy(),
                }
            if (not np.allclose(saved["rho_predicted"], aux["rho"].numpy(), rtol=0, atol=1e-10) or
                    not np.allclose(saved["pi_predicted"], aux["pi"].numpy(), rtol=0, atol=1e-10)):
                raise ValueError(f"V38 predicted controls do not replay: {key}")
            values = {}
            for mode in MODES:
                pred = saved[f"{mode}_prediction_std"]
                if not np.allclose(pred, replay[mode], rtol=0, atol=1e-10):
                    raise ValueError(f"V38 checkpoint intervention replay failed: {key}/{mode}")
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
                    raise ValueError(f"V38 residual or MSE does not replay: {key}/{mode}")
                values[mode] = (mse, float(residual.mean()))
            checked[key] = values
    comparisons = {}
    for mode in MODES[1:]:
        part = [row for row in evaluated["paired"] if row["comparator"] == mode]
        if len(part) != 18:
            raise ValueError(f"V38 paired coverage incomplete: {mode}")
        for row in part:
            natural = checked[(row["activation"], row["seed"])]["natural"]
            control = checked[(row["activation"], row["seed"])][mode]
            if (abs(control[0] - natural[0] - row["comparator_minus_natural_mse"]) > 1e-10 or
                    abs(control[1] - natural[1] - row["comparator_minus_natural_residual"]) > 1e-10):
                raise ValueError(f"V38 paired effect failed: {mode}")
        comparisons[mode] = {
            "natural_mse_seed_wins": sum(row["comparator_minus_natural_mse"] > 0 for row in part),
            "natural_residual_seed_wins": sum(row["comparator_minus_natural_residual"] > 0 for row in part),
            "natural_mse_mean_cell_wins": sum(sum(row["comparator_minus_natural_mse"] for row in part
                                               if row["activation"] == activation) > 0
                                           for activation in ACTIVATIONS),
            "natural_residual_mean_cell_wins": sum(sum(row["comparator_minus_natural_residual"] for row in part
                                                    if row["activation"] == activation) > 0
                                                for activation in ACTIVATIONS),
            "seed_pairs": 18, "cells": 6,
        }
    return {"status": "PASS_LRKZ_V38_18_FROZEN_MODELS_FOUR_MODE_VECTOR_REPLAY",
            "models": len(checked), "modes": MODES, "comparisons": comparisons,
            "model_weights_and_projector_fixed": True,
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
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
