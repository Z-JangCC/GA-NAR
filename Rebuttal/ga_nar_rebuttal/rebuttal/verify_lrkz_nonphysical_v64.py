"""Independently replay the 105-model V64 five-arm physical holdout."""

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
from rebuttal.run_lrkz_nonphysical_v63 import load_inputs


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_nonphysical_holdout_v64.json"
    old_config_path = root / "configs/lrkz_h7_revised_400e_v23.json"
    new_config_path = root / "configs/lrkz_nonphysical_controls_v63.json"
    label_root = root / "rebuttal_runs/LRKZ_H7_NONPHYSICAL_HOLDOUT_V64"
    label_summary_path = label_root / "summary.json"
    evaluation_root = root / "rebuttal_runs/LRKZ_H7_NONPHYSICAL_EVAL_V64"
    evaluation_path = evaluation_root / "summary.json"
    config, old, new, labels, evaluation = (
        json.loads(path.read_text()) for path in
        (config_path, old_config_path, new_config_path, label_summary_path, evaluation_path))
    if (evaluation["status"] != "LRKZ_V64_FIVE_ARM_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED" or
            evaluation["models"] != 105 or evaluation["settings"] != 7 or
            evaluation["paired_rows"] != 84 or len(evaluation["rows"]) != 105 or
            len(evaluation["summaries"]) != 35 or
            evaluation["variants"] != old["variants"] + new["variants"] or
            evaluation["source_hashes"]["config"] != sha(config_path) or
            evaluation["source_hashes"]["label_summary"] != sha(label_summary_path) or
            labels["source_hashes"]["config"] != sha(config_path) or
            not labels["models_frozen_before_holdout_generation"] or
            labels["model_evaluation_started"] or
            evaluation["model_selection_used_holdout"] or
            not evaluation["reviewer_specified_controls_retained"] or
            evaluation["original_appendix_j_certified"]):
        raise ValueError("V64 source, holdout or complete coverage invalid")
    rows = {(row["system"], row["activation"], row["variant"], row["seed"]): row
            for row in evaluation["rows"]}
    if len(rows) != 105:
        raise ValueError("V64 duplicate model row")
    torch.set_num_threads(4)
    replayed = {}
    for system, activations in old["systems"].items():
        label_path = label_root / system / "labels.npz"
        label_record = next(row for row in labels["systems"] if row["system"] == system)
        if (label_record["labels_sha256"] != sha(label_path) or
                label_record["input_overlap_original"] or
                any(record["count"] for record in label_record["prior_holdout_overlaps"].values())):
            raise ValueError(f"V64 label source or split invalid: {system}")
        with np.load(label_path, allow_pickle=False) as label_bank:
            q, z, saved_label_residual = (
                label_bank[key] for key in ("q", "z", "physical_residuals"))
        physics = make_system(system)
        label_residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(z, q)])
        if (not np.allclose(label_residual, saved_label_residual, rtol=0, atol=1e-10) or
                label_residual.max() > config["physical_residual_max"]):
            raise ValueError(f"V64 physical solver labels invalid: {system}")
        for activation in activations:
            for variant in config["variants"]:
                for seed in old["seeds"]:
                    key = system, activation, variant, seed
                    row = rows[key]
                    if variant in old["variants"]:
                        source, dataset_path, _, _, _, _, projector, _ = load_assets(
                            workspace, root, old, system, variant, seed)
                        model_root = root / config["source_frozen_review_controls"]
                    else:
                        source, dataset_path, _, projector, _ = load_inputs(
                            workspace, root, old, system, seed)
                        model_root = root / config["source_nonphysical_models"]
                    model_folder = model_root / system / activation / variant / str(seed)
                    checkpoint_path, metric_path = (
                        model_folder / "checkpoint.pt", model_folder / "metrics.json")
                    vector_path = (evaluation_root / system / activation / variant /
                                   str(seed) / "predictions.npz")
                    if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                            row["training_metrics_sha256"] != sha(metric_path) or
                            row["labels_sha256"] != sha(label_path) or
                            row["prediction_vectors_sha256"] != sha(vector_path)):
                        raise ValueError(f"V64 model or vector source changed: {key}")
                    with np.load(vector_path, allow_pickle=False) as vectors:
                        pred, physical, saved_residual = (
                            vectors[name] for name in
                            ("prediction_std", "physical_prediction", "physical_residuals"))
                    target_z = (z[:, source["retained_output_indices"].astype(int)]
                                if system == "ieee118_acpf" else z)
                    target = ((target_z - source["z_mean"]) /
                              source["z_scale"]).astype(np.float32)
                    mse = float(np.mean((pred - target) ** 2))
                    expected_physical = pred * source["z_scale"] + source["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty_like(physical)
                        full[:, source["retained_output_indices"].astype(int)] = expected_physical
                        full[:, source["removed_output_indices"].astype(int)] = source["fixed_output_values"]
                        expected_physical = full
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if (not np.allclose(physical, expected_physical, rtol=0, atol=1e-10) or
                            not np.allclose(residual, saved_residual, rtol=0, atol=1e-10) or
                            abs(mse - row["mse_std"]) > 1e-10 or
                            abs(float(residual.mean()) - row["residual_mean"]) > 1e-10):
                        raise ValueError(f"V64 metric/vector replay mismatch: {key}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(q.shape[1], target.shape[1], projector,
                                              activation, adapter_scale=old["training"]["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    x = ((q[:16] - source["q_mean"]) /
                         source["q_scale"]).astype(np.float32)
                    with torch.no_grad():
                        replay_pred = model(torch.from_numpy(x).double()).numpy()
                    if not np.allclose(replay_pred, pred[:16], rtol=0, atol=1e-10):
                        raise ValueError(f"V64 checkpoint prediction mismatch: {key}")
                    replayed[key] = row
    if len(replayed) != 105:
        raise ValueError("V64 verifier missed frozen checkpoints")
    pairs = {(row["system"], row["activation"], row["seed"], row["comparator"]): row
             for row in evaluation["paired"]}
    if len(pairs) != 84:
        raise ValueError("V64 paired comparison coverage incomplete")
    comparisons = {}
    for variant in config["variants"][1:]:
        part = [row for row in evaluation["paired"] if row["comparator"] == variant]
        for row in part:
            key = row["system"], row["activation"], row["seed"]
            control, physical = (replayed[(key[0], key[1], arm, key[2])]
                                 for arm in (variant, "physics_true"))
            if (abs(control["mse_std"] - physical["mse_std"] -
                    row["control_minus_physical_mse"]) > 1e-10 or
                    abs(control["residual_mean"] - physical["residual_mean"] -
                        row["control_minus_physical_residual"]) > 1e-10):
                raise ValueError("V64 paired effect differs from replay")
        settings = {(row["system"], row["activation"]) for row in part}
        comparisons[variant] = {
            "physical_residual_mean_setting_wins": sum(
                sum(row["control_minus_physical_residual"] for row in part
                    if (row["system"], row["activation"]) == setting) > 0
                for setting in settings),
            "physical_mse_mean_setting_wins": sum(
                sum(row["control_minus_physical_mse"] for row in part
                    if (row["system"], row["activation"]) == setting) > 0
                for setting in settings),
            "physical_residual_seed_wins": sum(
                row["control_minus_physical_residual"] > 0 for row in part),
            "physical_mse_seed_wins": sum(
                row["control_minus_physical_mse"] > 0 for row in part),
            "settings": len(settings), "paired_seeds": len(part),
        }
    return {
        "status": "PASS_LRKZ_V64_FIVE_ARM_105_CHECKPOINT_VECTOR_REPLAY",
        "models": 105, "settings": 7, "variants": config["variants"],
        "comparisons": comparisons,
        "same_new_holdout_for_all_arms": True,
        "reviewer_specified_controls_retained": True,
        "additional_nonphysical_controls_identified": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "label_summary": sha(label_summary_path),
                          "evaluation": sha(evaluation_path),
                          "verification_code": sha(Path(__file__))},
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
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]},
                     indent=2))


if __name__ == "__main__":
    main()
