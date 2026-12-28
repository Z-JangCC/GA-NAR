"""Evaluate every V70 P/R/U checkpoint on the untouched V71 holdout."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def evaluate(workspace: Path, root: Path, config_path: Path, output: Path,
             calibration_path: Path | None = None) -> dict:
    holdout = json.loads(config_path.read_text())
    train_path = root / holdout["training_protocol"]
    train = json.loads(train_path.read_text())
    source = json.loads((root / train["source_protocol"]).read_text())
    audit_path = root / holdout["training_verification"]
    audit = json.loads(audit_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_CALIBRATED_HOLDOUT_V71"
    labels_path = label_root / "summary.json"
    labels = json.loads(labels_path.read_text())
    if (holdout["protocol_id"] != "LRKZ_H7_CALIBRATED_THREE_ARM_FRESH_HOLDOUT_V71" or
            labels["status"] != "LRKZ_V71_FRESH_REAL_SOLVER_LABELS_UNEVALUATED" or
            labels["source_hashes"]["config"] != sha(config_path) or
            labels["source_hashes"]["training_audit"] != sha(audit_path) or
            not labels["models_frozen_before_holdout_generation"] or
            labels["model_evaluation_started"] or
            audit["status"] != "PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS" or
            audit["models"] != 63 or audit["source_hashes"]["config"] != sha(train_path) or
            not holdout["heldout_outcomes_not_used_for_selection"]):
        raise ValueError("V71 frozen labels or model audit invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    calibration = None
    choices = {}
    if calibration_path is not None:
        calibration = json.loads(calibration_path.read_text())
        calibration_config_path = root / "configs/lrkz_validation_calibration_v72.json"
        if (calibration["status"] != "LRKZ_V72_63_EQUAL_ARM_VALIDATION_CALIBRATIONS_FROZEN" or
                calibration["models"] != 63 or
                calibration["source_hashes"]["config"] != sha(calibration_config_path) or
                calibration["source_hashes"]["training_audit"] != sha(audit_path) or
                calibration["test_or_holdout_used_for_selection"]):
            raise ValueError("V72 calibration was not frozen before holdout evaluation")
        choices = {row["key"]: row for row in calibration["choices"]}
        if len(choices) != 63:
            raise ValueError("V72 calibration matrix is incomplete")
    torch.set_num_threads(4)
    model_root = root / holdout["training_root"]
    rows = []
    for system, activations in train["systems"].items():
        label_path = label_root / system / "labels.npz"
        label_record = next(row for row in labels["systems"] if row["system"] == system)
        if (label_record["labels_sha256"] != sha(label_path) or
                label_record["input_overlap_original"] or
                any(item["count"] for item in label_record["prior_holdout_overlaps"].values())):
            raise ValueError(f"V71 label verification failed: {system}")
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        dataset_path, target_path, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            normalization = {key: data[key] for key in data.files}
        with np.load(target_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
        x = ((q - normalization["q_mean"]) / normalization["q_scale"]).astype(np.float32)
        z_target = (z[:, normalization["retained_output_indices"].astype(int)]
                    if system == "ieee118_acpf" else z)
        y = ((z_target - normalization["z_mean"]) / normalization["z_scale"]).astype(np.float32)
        physics = make_system(system)
        for activation in activations:
            for variant in train["variants"]:
                for seed in train["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path = folder / "metrics.json"
                    checkpoint_path = folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    hashes = metric["source_hashes"]
                    if (metric["status"] != "LRKZ_V70_FROZEN_VALIDATION_SELECTED_CHECKPOINT" or
                            metric["epochs_completed"] != train["epochs"] or
                            hashes["config"] != sha(train_path) or
                            hashes["dataset"] != sha(dataset_path) or
                            hashes["targets"] != sha(target_path) or
                            hashes["checkpoint"] != sha(checkpoint_path) or
                            metric["test_or_holdout_used_for_training_or_selection"]):
                        raise ValueError(f"V71 selected checkpoint mismatch: {folder}")
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    model = CalibratedGANR(
                        q.shape[1], y.shape[1], projectors[projector_index], activation,
                        adapter_scale=train["adapter_scale"],
                        allocation_temperature=train["initial_temperature_by_system"][system])
                    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model.load_state_dict(state["state_dict"], strict=True)
                    model = model.double().eval()
                    selected_temperature = metric["learned_temperature"]
                    if calibration is not None:
                        key = f"{system}/{activation}/{variant}/{seed}"
                        choice = choices[key]
                        if choice["checkpoint_sha256"] != sha(checkpoint_path):
                            raise ValueError(f"V72 calibration checkpoint mismatch: {folder}")
                        selected_temperature = choice["selected_temperature"]
                        with torch.no_grad():
                            model.log_allocation_temperature.fill_(math.log(selected_temperature))
                    with torch.no_grad():
                        prediction = np.concatenate([
                            model(torch.from_numpy(x[start:start + 256]).double()).numpy()
                            for start in range(0, len(x), 256)])
                    physical = prediction * normalization["z_scale"] + normalization["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty((len(q), int(normalization["original_output_dimension"])))
                        full[:, normalization["retained_output_indices"].astype(int)] = physical
                        full[:, normalization["removed_output_indices"].astype(int)] = normalization["fixed_output_values"]
                        physical = full
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
                        raise ValueError(f"V71 nonfinite prediction: {folder}")
                    vector_folder = output / system / activation / variant / str(seed)
                    vector_folder.mkdir(parents=True)
                    vector_path = vector_folder / "predictions.npz"
                    np.savez_compressed(vector_path, prediction_std=prediction,
                                        physical_prediction=physical,
                                        physical_residuals=residual)
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "holdout_count": len(q),
                                 "mse_std": float(np.mean((prediction - y) ** 2)),
                                 "residual_mean": float(residual.mean()),
                                 "trainable_parameters": metric["trainable_parameters"],
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"],
                                 "learned_temperature": metric["learned_temperature"],
                                 "evaluation_temperature": selected_temperature,
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "training_metrics_sha256": sha(metric_path),
                                 "labels_sha256": sha(label_path),
                                 "prediction_vectors_sha256": sha(vector_path)})
                    print(f"V71 {system}/{activation}/{variant}/{seed} evaluated", flush=True)
    if len(rows) != 63:
        raise ValueError("V71 incomplete model matrix")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    paired, summaries = [], []
    for system, activations in train["systems"].items():
        for activation in activations:
            for seed in train["seeds"]:
                capacities = {lookup[(system, activation, variant, seed)]["trainable_parameters"]
                              for variant in train["variants"]}
                if len(capacities) != 1:
                    raise ValueError(f"V71 unequal arm capacity: {system}/{activation}/{seed}")
                physical = lookup[(system, activation, "physics_true", seed)]
                for variant in train["variants"][1:]:
                    control = lookup[(system, activation, variant, seed)]
                    paired.append({"system": system, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "control_minus_physical_mse": control["mse_std"] - physical["mse_std"],
                                   "control_minus_physical_residual":
                                       control["residual_mean"] - physical["residual_mean"]})
            for variant in train["variants"]:
                part = [lookup[(system, activation, variant, seed)] for seed in train["seeds"]]
                summaries.append({"system": system, "activation": activation,
                                  "variant": variant, "seed_count": len(part),
                                  "mse_mean": statistics.mean(row["mse_std"] for row in part),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part)})
    report = {"status": ("LRKZ_V72_VALIDATION_CALIBRATED_NEW_HOLDOUT_COMPLETE"
                         if calibration is not None else
                         "LRKZ_V71_THREE_ARM_NEW_HOLDOUT_COMPLETE"),
              "models": 63, "settings": 7, "variants": train["variants"],
              "paired_rows": len(paired), "rows": rows, "paired": paired,
              "summaries": summaries,
              "model_selection_used_holdout": False,
              "validation_calibration_applied": calibration is not None,
              "submitted_architecture_unchanged": False,
              "source_hashes": {"config": sha(config_path),
                                "training_config": sha(train_path),
                                "training_audit": sha(audit_path),
                                "label_summary": sha(labels_path),
                                "calibration": sha(calibration_path) if calibration_path else None,
                                "evaluator": sha(Path(__file__))}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    report = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve(),
                      args.calibration.resolve() if args.calibration else None)
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
