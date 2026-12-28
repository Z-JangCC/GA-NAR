"""Recompute V24 independent-holdout metrics and frozen V23 outputs."""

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
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_h7_independent_holdout_v24.json"
    v21_config_path = root / "configs/lrkz_h7_revised_400e_v23.json"
    labels_summary_path = root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24/summary.json"
    eval_root = root / "rebuttal_runs/LRKZ_H7_HOLDOUT_EVAL_V24"
    eval_summary_path = eval_root / "summary.json"
    config, v21, labels_summary, evaluated = (json.loads(path.read_text()) for path in
        (config_path, v21_config_path, labels_summary_path, eval_summary_path))
    if (evaluated["status"] != "LRKZ_H7_V24_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED" or
            evaluated["models"] != 63 or evaluated["seed_pairs"] != 42 or
            evaluated["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["labels_summary"] != sha(labels_summary_path) or
            labels_summary["config_sha256"] != sha(config_path) or
            not labels_summary["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            evaluated["model_selection_used_holdout"] or evaluated["appendix_j_certified"]):
        raise ValueError("V24 holdout or model provenance incomplete")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    checked = []
    for system, activations in v21["systems"].items():
        label_path = root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24" / system / "labels.npz"
        recorded = next(r for r in labels_summary["systems"] if r["system"] == system)
        if (sha(label_path) != recorded["labels_sha256"] or
                recorded["input_overlap_original"] or
                any(item["overlap"] for item in recorded["prior_holdout_overlaps"].values())):
            raise ValueError(f"V24 {system} labels changed or overlap original inputs")
        with np.load(label_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
        physical_system = make_system(system)
        for activation in activations:
            for variant in v21["variants"]:
                for seed in v21["seeds"]:
                    original, dataset_path, _, _, _, _, projector, _ = load_assets(
                        workspace, root, v21, system, variant, seed)
                    folder = eval_root / system / activation / variant / str(seed)
                    vectors_path = folder / "predictions.npz"
                    saved_row = next(r for r in evaluated["rows"] if
                        (r["system"], r["activation"], r["variant"], r["seed"]) ==
                        (system, activation, variant, seed))
                    checkpoint_path = root / config["model_source"] / system / activation / variant / str(seed) / "checkpoint.pt"
                    if (saved_row["prediction_vectors_sha256"] != sha(vectors_path) or
                            saved_row["checkpoint_sha256"] != sha(checkpoint_path) or
                            saved_row["v24_labels_sha256"] != sha(label_path)):
                        raise ValueError("V24 model or prediction vector hash changed")
                    with np.load(vectors_path, allow_pickle=False) as vectors:
                        pred, physical, saved_residual = (vectors[key] for key in
                            ("prediction_std", "physical_prediction", "physical_residuals"))
                    z_target = (z[:, original["retained_output_indices"].astype(int)]
                                if system == "ieee118_acpf" else z)
                    standardized_target = ((z_target - original["z_mean"]) /
                                           original["z_scale"]).astype(np.float32)
                    mse = float(np.mean((pred - standardized_target) ** 2))
                    expected_physical = pred * original["z_scale"] + original["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty_like(physical)
                        full[:, original["retained_output_indices"].astype(int)] = expected_physical
                        full[:, original["removed_output_indices"].astype(int)] = original["fixed_output_values"]
                        expected_physical = full
                    if not np.allclose(physical, expected_physical, rtol=0, atol=1e-10):
                        raise ValueError("V24 physical prediction reconstruction differs")
                    residuals = np.asarray([
                        np.linalg.norm(physical_system.residual(state, parameter)) /
                        math.sqrt(physical_system.state_dimension)
                        for state, parameter in zip(physical, q)])
                    residual_mean = float(residuals.mean())
                    if (not np.allclose(residuals, saved_residual, rtol=0, atol=1e-10) or
                            abs(mse - saved_row["mse_std"]) > 1e-10 or
                            abs(residual_mean - saved_row["residual_mean"]) > 1e-10):
                        raise ValueError("V24 metrics differ from saved prediction vectors")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(q.shape[1], standardized_target.shape[1], projector,
                                              activation, adapter_scale=v21["training"]["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    x = ((q[:32] - original["q_mean"]) / original["q_scale"]).astype(np.float32)
                    with torch.no_grad():
                        replay = model(torch.from_numpy(x).double()).numpy()
                    if not np.allclose(replay, pred[:32], rtol=0, atol=1e-10):
                        raise ValueError("V24 frozen checkpoint replay differs")
                    checked.append((system, activation, variant, seed, mse, residual_mean))
    if len(checked) != 63 or len(set(row[:4] for row in checked)) != 63:
        raise ValueError("V24 verifier did not cover 63 unique models")
    lookup = {(s, a, v, seed): (mse, residual) for s, a, v, seed, mse, residual in checked}
    paired = []
    for system, activations in v21["systems"].items():
        for activation in activations:
            for seed in v21["seeds"]:
                base = lookup[(system, activation, "physics_true", seed)]
                for variant in ("projector_random", "allocation_uniform"):
                    other = lookup[(system, activation, variant, seed)]
                    paired.append((system, activation, seed, variant,
                                   other[0] - base[0], other[1] - base[1]))
    for expected in evaluated["paired"]:
        row = next(row for row in paired if row[:4] ==
                   (expected["system"], expected["activation"], expected["seed"], expected["comparator"]))
        if (abs(row[4] - expected["comparator_minus_physical_mse"]) > 1e-10 or
                abs(row[5] - expected["comparator_minus_physical_residual"]) > 1e-10):
            raise ValueError("V24 paired difference differs from vectors")
    comparisons = {}
    for variant in ("projector_random", "allocation_uniform"):
        part = [row for row in paired if row[3] == variant]
        cells = {(row[0], row[1]) for row in part}
        comparisons[variant] = {
            "physical_mse_seed_wins": sum(row[4] > 0 for row in part),
            "physical_residual_seed_wins": sum(row[5] > 0 for row in part),
            "physical_mse_mean_cell_wins": sum(sum(row[4] for row in part if row[:2] == cell) > 0 for cell in cells),
            "physical_residual_mean_cell_wins": sum(sum(row[5] for row in part if row[:2] == cell) > 0 for cell in cells),
            "seed_pairs": len(part), "cells": len(cells)}
    return {"status": "PASS_LRKZ_H7_V24_63_FROZEN_MODELS_INDEPENDENT_HOLDOUT",
            "models": len(checked), "settings": 7,
            "comparisons": comparisons,
            "model_selection_used_holdout": False,
            "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path),
                              "labels_summary": sha(labels_summary_path),
                              "evaluation_summary": sha(eval_summary_path),
                              "verification_code": sha(Path(__file__))},
            "scope": "All 63 frozen V23 checkpoints, each with 1000 new real-solver inputs; full saved-prediction, physical-residual and paired-effect replay. New V24 holdout is evaluation-only and does not certify original Appendix J."}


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
