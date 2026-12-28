"""Replay all selected V65 checkpoints and V66 five-arm physical metrics."""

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
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_equal_search_holdout_v66.json"
    config = json.loads(config_path.read_text())
    training_path = root / config["training_protocol"]
    training = json.loads(training_path.read_text())
    selection_path = root / config["selection_report"]
    selection = json.loads(selection_path.read_text())
    training_audit_path = root / config["training_verification"]
    training_audit = json.loads(training_audit_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_HOLDOUT_V66"
    labels_path = label_root / "summary.json"
    labels = json.loads(labels_path.read_text())
    evaluation_root = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_EVAL_V66"
    evaluation_path = evaluation_root / "summary.json"
    report = json.loads(evaluation_path.read_text())
    if (report["status"] != "LRKZ_V66_EQUAL_SEARCH_FIVE_ARM_NEW_HOLDOUT_EVALUATED" or
            report["models"] != 105 or report["settings"] != 7 or
            report["paired_rows"] != 84 or len(report["rows"]) != 105 or
            len(report["summaries"]) != 35 or
            report["variants"] != training["variants"] or
            report["source_hashes"]["config"] != sha(config_path) or
            report["source_hashes"]["training_config"] != sha(training_path) or
            report["source_hashes"]["selection"] != sha(selection_path) or
            report["source_hashes"]["training_audit"] != sha(training_audit_path) or
            report["source_hashes"]["label_summary"] != sha(labels_path) or
            report["model_selection_used_holdout"] or
            not report["equal_candidate_grid_and_training_budget"] or
            report["original_appendix_j_certified"] or
            labels["status"] != "LRKZ_V66_FRESH_REAL_SOLVER_LABELS_UNEVALUATED" or
            not labels["models_frozen_before_holdout_generation"] or
            labels["model_evaluation_started"] or
            training_audit["status"] != "PASS_LRKZ_V65_140_EQUAL_BUDGET_SEARCH_CHECKPOINTS" or
            training_audit["selected_models"] != 105):
        raise ValueError("V66 frozen source, complete matrix or holdout invalid")
    rows = {(row["system"], row["activation"], row["variant"], row["seed"]): row
            for row in report["rows"]}
    if len(rows) != 105:
        raise ValueError("V66 duplicate or missing model row")
    torch.set_num_threads(4)
    replayed = {}
    for system, activations in training["systems"].items():
        label_path = label_root / system / "labels.npz"
        label_record = next(row for row in labels["systems"] if row["system"] == system)
        if (label_record["labels_sha256"] != sha(label_path) or
                label_record["input_overlap_original"] or
                any(item["count"] for item in label_record["prior_holdout_overlaps"].values())):
            raise ValueError(f"V66 label split/source invalid: {system}")
        with np.load(label_path, allow_pickle=False) as bank:
            q, z, label_residuals = (bank[key] for key in
                                     ("q", "z", "physical_residuals"))
        physics = make_system(system)
        checked_label_residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(z, q)])
        if (not np.allclose(checked_label_residual, label_residuals, rtol=0, atol=1e-10) or
                label_residuals.max() > config["physical_residual_max"]):
            raise ValueError(f"V66 solver labels fail physical replay: {system}")
        dataset_path, target_path, _ = source_paths(workspace, root, training, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            source = {key: data[key] for key in data.files}
        with np.load(target_path, allow_pickle=False) as targets:
            projectors = targets["projectors"]
        x = ((q[:16] - source["q_mean"]) / source["q_scale"]).astype(np.float32)
        target_z = (z[:, source["retained_output_indices"].astype(int)]
                    if system == "ieee118_acpf" else z)
        y = ((target_z - source["z_mean"]) / source["z_scale"]).astype(np.float32)
        for activation in activations:
            for variant in training["variants"]:
                candidate = selection["selected_candidates"][f"{system}/{activation}/{variant}"]
                budget = training["candidate_grid"][candidate]
                for seed in training["seeds"]:
                    key = system, activation, variant, seed
                    row = rows[key]
                    folder = (root / config["training_root"] / system / activation /
                              variant / candidate / str(seed))
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    vector_path = (evaluation_root / system / activation / variant /
                                   str(seed) / "predictions.npz")
                    if (row["candidate"] != candidate or
                            row["checkpoint_sha256"] != sha(checkpoint_path) or
                            row["training_metrics_sha256"] != sha(metric_path) or
                            row["labels_sha256"] != sha(label_path) or
                            row["prediction_vectors_sha256"] != sha(vector_path)):
                        raise ValueError(f"V66 source hash mismatch: {key}")
                    with np.load(vector_path, allow_pickle=False) as vectors:
                        pred, physical, residuals = (
                            vectors[name] for name in
                            ("prediction_std", "physical_prediction", "physical_residuals"))
                    mse = float(np.mean((pred - y) ** 2))
                    expected_physical = pred * source["z_scale"] + source["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty_like(physical)
                        full[:, source["retained_output_indices"].astype(int)] = expected_physical
                        full[:, source["removed_output_indices"].astype(int)] = source["fixed_output_values"]
                        expected_physical = full
                    checked_residuals = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if (not np.allclose(physical, expected_physical, rtol=0, atol=1e-10) or
                            not np.allclose(residuals, checked_residuals, rtol=0, atol=1e-10) or
                            abs(mse - row["mse_std"]) > 1e-10 or
                            abs(float(checked_residuals.mean()) - row["residual_mean"]) > 1e-10):
                        raise ValueError(f"V66 saved vector metric mismatch: {key}")
                    projector_index = (seed + 1 if variant in
                                       ("projector_random", "random_input_conditioning",
                                        "random_uniform_no_physics") else 0)
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(q.shape[1], y.shape[1],
                                              projectors[projector_index], activation,
                                              adapter_scale=budget["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    with torch.no_grad():
                        replay_pred = model(torch.from_numpy(x).double()).numpy()
                    if not np.allclose(replay_pred, pred[:16], rtol=0, atol=1e-10):
                        raise ValueError(f"V66 checkpoint prediction mismatch: {key}")
                    replayed[key] = row
    if len(replayed) != 105 or len(report["paired"]) != 84:
        raise ValueError("V66 complete replay or paired coverage missing")
    comparisons = {}
    for variant in training["variants"][1:]:
        part = [row for row in report["paired"] if row["comparator"] == variant]
        settings = {(row["system"], row["activation"]) for row in part}
        if len(part) != 21 or len(settings) != 7:
            raise ValueError(f"V66 paired {variant} coverage incomplete")
        for row in part:
            key = row["system"], row["activation"], row["seed"]
            control, physical = (replayed[(key[0], key[1], arm, key[2])]
                                 for arm in (variant, "physics_true"))
            if (abs(control["mse_std"] - physical["mse_std"] -
                    row["control_minus_physical_mse"]) > 1e-10 or
                    abs(control["residual_mean"] - physical["residual_mean"] -
                        row["control_minus_physical_residual"]) > 1e-10):
                raise ValueError(f"V66 paired {variant} difference differs")
        comparisons[variant] = {
            "physical_residual_setting_wins": sum(
                sum(row["control_minus_physical_residual"] for row in part
                    if (row["system"], row["activation"]) == setting) > 0
                for setting in settings),
            "physical_mse_setting_wins": sum(
                sum(row["control_minus_physical_mse"] for row in part
                    if (row["system"], row["activation"]) == setting) > 0
                for setting in settings),
            "physical_residual_seed_wins": sum(
                row["control_minus_physical_residual"] > 0 for row in part),
            "physical_mse_seed_wins": sum(
                row["control_minus_physical_mse"] > 0 for row in part),
            "settings": 7, "paired_seeds": 21,
        }
    return {
        "status": "PASS_LRKZ_V66_105_SELECTED_CHECKPOINT_VECTOR_REPLAY",
        "models": 105, "settings": 7, "comparisons": comparisons,
        "equal_search_budget_verified": True,
        "new_holdout_after_model_freeze": True,
        "all_five_arms_same_physical_inputs": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "training_audit": sha(training_audit_path),
                          "selection": sha(selection_path),
                          "labels": sha(labels_path),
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
