"""Independently replay all V33 prediction vectors and paired residuals."""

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
from rebuttal.run_lrkz_full18_v32 import SYSTEMS, VARIANTS
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_full18_holdout_v33.json"
    train_path = root / "configs/lrkz_full18_active_v32.json"
    labels_summary_path = root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/summary.json"
    eval_root = root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_EVAL_V33"
    eval_summary_path = eval_root / "summary.json"
    config, train, labels_summary, evaluated = (json.loads(path.read_text()) for path in
        (config_path, train_path, labels_summary_path, eval_summary_path))
    if (evaluated["status"] != "LRKZ_FULL18_V33_FROZEN_MODELS_FRESH_HOLDOUT_EVALUATED" or
            evaluated["models"] != 162 or evaluated["settings"] != 18 or
            evaluated["seed_pairs"] != 108 or
            evaluated["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["labels_summary"] != sha(labels_summary_path) or
            labels_summary["config_sha256"] != sha(config_path) or
            not labels_summary["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            evaluated["model_selection_used_holdout"] or evaluated["appendix_j_certified"] or
            train["systems"] != SYSTEMS or train["variants"] != VARIANTS):
        raise ValueError("V33 source or coverage invalid")
    records = {(r["system"], r["activation"], r["variant"], r["seed"]): r
               for r in evaluated["rows"]}
    if len(records) != 162:
        raise ValueError("V33 duplicate or missing evaluation rows")
    torch.set_num_threads(4)
    checked = []
    for system, activations in SYSTEMS.items():
        label_path = root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33" / system / "labels.npz"
        source = next(row for row in labels_summary["systems"] if row["system"] == system)
        if (sha(label_path) != source["labels_sha256"] or source["input_overlap_original"] or
                any(row["overlap"] for row in source["prior_holdout_overlaps"].values())):
            raise ValueError(f"V33 label integrity failed: {system}")
        with np.load(label_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
            saved_label_residuals = labels["physical_residuals"]
        physics = make_system(system)
        checked_label_residuals = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
        if (not np.allclose(checked_label_residuals, saved_label_residuals, rtol=0, atol=1e-10) or
                saved_label_residuals.max() > config["physical_residual_max"]):
            raise ValueError(f"V33 physical label residual mismatch: {system}")
        for activation in activations:
            for variant in VARIANTS:
                for seed in train["seeds"]:
                    key = (system, activation, variant, seed)
                    row = records[key]
                    original, dataset_path, _, _, _, _, projector, _ = load_assets(
                        workspace, root, train, system, variant, seed)
                    folder = eval_root / system / activation / variant / str(seed)
                    vectors_path = folder / "predictions.npz"
                    checkpoint_path = root / config["model_source"] / system / activation / variant / str(seed) / "checkpoint.pt"
                    if (row["prediction_vectors_sha256"] != sha(vectors_path) or
                            row["checkpoint_sha256"] != sha(checkpoint_path) or
                            row["v33_labels_sha256"] != sha(label_path)):
                        raise ValueError(f"V33 vector or model hash changed: {key}")
                    with np.load(vectors_path, allow_pickle=False) as vectors:
                        pred, physical, residual_saved = (vectors[name] for name in
                            ("prediction_std", "physical_prediction", "physical_residuals"))
                    z_target = (z[:, original["retained_output_indices"].astype(int)]
                                if system == "ieee118_acpf" else z)
                    target = ((z_target - original["z_mean"]) / original["z_scale"]).astype(np.float32)
                    mse = float(np.mean((pred - target) ** 2))
                    nrmse = float(np.sqrt(np.sum((pred - target) ** 2) /
                                           np.sum((target - target.mean(axis=0, keepdims=True)) ** 2)))
                    expected_physical = pred * original["z_scale"] + original["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty_like(physical)
                        full[:, original["retained_output_indices"].astype(int)] = expected_physical
                        full[:, original["removed_output_indices"].astype(int)] = original["fixed_output_values"]
                        expected_physical = full
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if (not np.allclose(physical, expected_physical, rtol=0, atol=1e-10) or
                            not np.allclose(residual, residual_saved, rtol=0, atol=1e-10) or
                            abs(mse - row["mse_std"]) > 1e-10 or
                            abs(nrmse - row["nrmse_std"]) > 1e-10 or
                            abs(float(residual.mean()) - row["residual_mean"]) > 1e-10):
                        raise ValueError(f"V33 metrics differ from saved vectors: {key}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(q.shape[1], target.shape[1], projector,
                                              activation, adapter_scale=train["training"]["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    x = ((q[:16] - original["q_mean"]) / original["q_scale"]).astype(np.float32)
                    with torch.no_grad():
                        replay = model(torch.from_numpy(x).double()).numpy()
                    if not np.allclose(replay, pred[:16], rtol=0, atol=1e-10):
                        raise ValueError(f"V33 checkpoint does not reproduce vectors: {key}")
                    checked.append({"system": system, "activation": activation,
                                    "variant": variant, "seed": seed,
                                    "mse_std": mse, "residual_mean": float(residual.mean())})
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in checked}
    for row in evaluated["paired"]:
        key = (row["system"], row["activation"], row["seed"])
        physical = lookup[(key[0], key[1], "physics_true", key[2])]
        control = lookup[(key[0], key[1], row["comparator"], key[2])]
        if (abs(control["mse_std"] - physical["mse_std"] - row["control_minus_physical_mse"]) > 1e-10 or
                abs(control["residual_mean"] - physical["residual_mean"] -
                    row["control_minus_physical_residual"]) > 1e-10):
            raise ValueError("V33 paired difference does not replay")
    comparisons = {}
    for variant in ("projector_random", "allocation_uniform"):
        part = [row for row in evaluated["paired"] if row["comparator"] == variant]
        cells = {(row["system"], row["activation"]) for row in part}
        comparisons[variant] = {
            "physical_mse_seed_wins": sum(row["control_minus_physical_mse"] > 0 for row in part),
            "physical_residual_seed_wins": sum(row["control_minus_physical_residual"] > 0 for row in part),
            "physical_mse_mean_cell_wins": sum(
                sum(row["control_minus_physical_mse"] for row in part if
                    (row["system"], row["activation"]) == cell) > 0 for cell in cells),
            "physical_residual_mean_cell_wins": sum(
                sum(row["control_minus_physical_residual"] for row in part if
                    (row["system"], row["activation"]) == cell) > 0 for cell in cells),
            "seed_pairs": len(part), "cells": len(cells),
        }
    return {
        "status": "PASS_LRKZ_FULL18_V33_162_FROZEN_MODELS_VECTOR_REPLAY",
        "models": len(checked), "settings": 18,
        "comparisons": comparisons,
        "model_selection_used_holdout": False, "appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "train_protocol": sha(train_path),
                          "labels_summary": sha(labels_summary_path),
                          "evaluation_summary": sha(eval_summary_path),
                          "verification_code": sha(Path(__file__))},
        "scope": "All 162 V32 checkpoints replayed on 1000 fresh real-solver samples per system; full prediction, physical residual, and paired-effect verification."
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
