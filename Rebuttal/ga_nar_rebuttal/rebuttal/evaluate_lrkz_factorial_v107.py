"""Evaluate all 84 frozen P/R/exact-U/random-exact-U models together."""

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


def evaluate(workspace: Path, root: Path, config_path: Path,
             output: Path) -> dict:
    config = json.loads(config_path.read_text())
    training_path = root / config["source_training_protocol"]
    training = json.loads(training_path.read_text())
    source = json.loads((root / training["source_training_data_protocol"]).read_text())
    core_audit_path = root / config["source_core_training_verification"]
    ru_audit_path = root / config["source_ru_training_verification"]
    core_audit = json.loads(core_audit_path.read_text())
    ru_audit = json.loads(ru_audit_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_FACTORIAL_HOLDOUT_V107"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_FOUR_ARM_FACTORIAL_FRESH_HOLDOUT_V107" or
            labels["status"] != "LRKZ_V107_FRESH_FACTORIAL_LABELS_UNEVALUATED" or
            labels["models_frozen_before_labels"] != 84 or
            labels["source_hashes"]["config"] != sha(config_path) or
            labels["source_hashes"]["core_training_audit"] != sha(core_audit_path) or
            labels["source_hashes"]["ru_training_audit"] != sha(ru_audit_path) or
            core_audit["status"] != "PASS_LRKZ_V99_63_EXACT_TRACE_MATCHED_CHECKPOINTS" or
            core_audit["models"] != 63 or
            ru_audit["status"] !=
                "PASS_LRKZ_V106_21_MATCHED_RANDOM_EXACT_UNIFORM_CHECKPOINTS" or
            ru_audit["models"] != 21 or
            config["test_or_holdout_used_for_model_selection"] or
            output.exists()):
        raise ValueError("V107 frozen factorial source or labels invalid")
    frozen = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in labels["frozen_models"]}
    core_model_root = root / "rebuttal_runs/LRKZ_EXACT_TRACE_TRAIN_V99"
    ru_model_root = root / "rebuttal_runs/LRKZ_FACTORIAL_RU_TRAIN_V106"
    target_root = root / training["target_root"]
    rows = []
    torch.set_num_threads(4)
    for system, activations in training["systems"].items():
        label_path = label_root / system / "labels.npz"
        label_record = next(row for row in labels["systems"] if row["system"] == system)
        if (label_record["labels_sha256"] != sha(label_path) or
                label_record["exact_input_overlap"]):
            raise ValueError(f"V107 label provenance invalid: {system}")
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            norm = {key: data[key] for key in data.files}
        with np.load(target_root / system / "targets.npz", allow_pickle=False) as bank:
            projectors = bank["projectors"]
        x = ((q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
        z_target = (z[:, norm["retained_output_indices"].astype(int)]
                    if system == "ieee118_acpf" else z)
        y = ((z_target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        physics = make_system(system)
        for activation in activations:
            for variant in config["variants"]:
                for seed in training["seeds"]:
                    key = system, activation, variant, seed
                    model_root = (ru_model_root if variant == "random_uniform_exact"
                                  else core_model_root)
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    locked = frozen[key]
                    expected_status = ("LRKZ_V106_RANDOM_PROJECTOR_EXACT_UNIFORM_CHECKPOINT"
                                       if variant == "random_uniform_exact" else
                                       "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT")
                    if (metric["status"] != expected_status or
                            locked["checkpoint_sha256"] != sha(checkpoint_path) or
                            locked["metrics_sha256"] != sha(metric_path) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_or_holdout_used_for_training_or_selection"]):
                        raise ValueError(f"V107 model source changed: {key}")
                    index = seed + 1 if variant in (
                        "projector_random", "random_uniform_exact") else 0
                    model = CalibratedGANR(q.shape[1], y.shape[1],
                                           projectors[index], activation,
                                           adapter_scale=training["stage_b"]["adapter_scale"],
                                           allocation_temperature=1.0)
                    payload = torch.load(checkpoint_path, map_location="cpu",
                                         weights_only=True)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    predictions, allocations = [], []
                    with torch.no_grad():
                        for start in range(0, len(x), 256):
                            pred, aux = model(
                                torch.from_numpy(x[start:start + 256]).double(),
                                return_aux=True)
                            predictions.append(pred.numpy())
                            allocations.append(aux["pi"].numpy())
                    prediction = np.concatenate(predictions)
                    pi = np.concatenate(allocations)
                    uniform_deviation = float(np.max(np.abs(pi - .5)))
                    if (variant in ("allocation_uniform_exact", "random_uniform_exact") and
                            uniform_deviation >
                            training["uniform_realized_allocation_tolerance"]):
                        raise ValueError(f"V107 exact-uniform inference differs: {key}")
                    physical = prediction * norm["z_scale"] + norm["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty((len(q), int(norm["original_output_dimension"])))
                        full[:, norm["retained_output_indices"].astype(int)] = physical
                        full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
                        physical = full
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
                        raise ValueError(f"V107 nonfinite result: {key}")
                    vector_folder = output / system / activation / variant / str(seed)
                    vector_folder.mkdir(parents=True)
                    vector_path = vector_folder / "predictions.npz"
                    np.savez_compressed(vector_path, prediction_std=prediction,
                                        physical_prediction=physical,
                                        physical_residuals=residual,
                                        predicted_pi=pi)
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "holdout_count": len(q),
                                 "mse_std": float(np.mean((prediction - y) ** 2)),
                                 "residual_mean": float(residual.mean()),
                                 "residual_p95": float(np.quantile(residual, .95)),
                                 "uniform_inference_max_abs_deviation": uniform_deviation,
                                 "descriptor_val_pi_fit_ratio":
                                     metric["descriptor_val_pi_fit_ratio"],
                                 "stage_b_trainable_parameters":
                                     metric["stage_b_trainable_parameters"],
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "training_metrics_sha256": sha(metric_path),
                                 "labels_sha256": sha(label_path),
                                 "prediction_vectors_sha256": sha(vector_path)})
                    print(f"V107 {system}/{activation}/{variant}/{seed} evaluated",
                          flush=True)
    if len(rows) != 84:
        raise ValueError("V107 incomplete four-arm model matrix")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    summaries, paired = [], []
    for system, activations in training["systems"].items():
        for activation in activations:
            for seed in training["seeds"]:
                capacities = {lookup[(system, activation, variant, seed)]
                              ["stage_b_trainable_parameters"]
                              for variant in config["variants"]}
                if len(capacities) != 1:
                    raise ValueError(f"V107 unequal factorial capacity: {system}/{activation}")
                p = lookup[(system, activation, "physics_true", seed)]
                for variant in config["variants"][1:]:
                    control = lookup[(system, activation, variant, seed)]
                    paired.append({"system": system, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "control_minus_physical_residual":
                                       control["residual_mean"] - p["residual_mean"],
                                   "control_minus_physical_mse":
                                       control["mse_std"] - p["mse_std"]})
            for variant in config["variants"]:
                part = [lookup[(system, activation, variant, seed)]
                        for seed in training["seeds"]]
                summaries.append({"system": system, "activation": activation,
                                  "variant": variant, "seed_count": len(part),
                                  "mse_mean": statistics.mean(row["mse_std"] for row in part),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                                  "residual_mean": statistics.mean(
                                      row["residual_mean"] for row in part),
                                  "residual_sample_sd": statistics.stdev(
                                      row["residual_mean"] for row in part),
                                  "residual_p95_mean": statistics.mean(
                                      row["residual_p95"] for row in part),
                                  "descriptor_val_pi_fit_ratio_mean": statistics.mean(
                                      row["descriptor_val_pi_fit_ratio"] for row in part)})
    result = {"status": "LRKZ_V107_FOUR_ARM_FACTORIAL_NEW_HOLDOUT_COMPLETE",
              "systems": 3, "settings": 7, "models": 84,
              "rows": rows, "summaries": summaries, "paired": paired,
              "uniform_inference_exact": all(
                  row["uniform_inference_max_abs_deviation"] <=
                  training["uniform_realized_allocation_tolerance"]
                  for row in rows if row["variant"] in
                  ("allocation_uniform_exact", "random_uniform_exact")),
              "model_selection_used_holdout": False,
              "source_hashes": {"config": sha(config_path),
                                "core_training_audit": sha(core_audit_path),
                                "ru_training_audit": sha(ru_audit_path),
                                "label_summary": sha(label_summary_path),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "models": result["models"],
                      "uniform_inference_exact": result["uniform_inference_exact"]},
                     indent=2))


if __name__ == "__main__":
    main()
