"""Evaluate all 63 frozen exact-trace P/R/U models on fresh solver labels."""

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
    audit_path = root / config["source_training_verification"]
    audit = json.loads(audit_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_EXACT_TRACE_HOLDOUT_V100"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_EXACT_TRACE_FRESH_HOLDOUT_V100" or
            labels["status"] != "LRKZ_V100_FRESH_THREE_SYSTEM_LABELS_UNEVALUATED" or
            labels["models_frozen_before_labels"] != 63 or
            labels["source_hashes"]["config"] != sha(config_path) or
            labels["source_hashes"]["training_audit"] != sha(audit_path) or
            audit["status"] != "PASS_LRKZ_V99_63_EXACT_TRACE_MATCHED_CHECKPOINTS" or
            audit["models"] != 63 or
            config["test_or_holdout_used_for_model_selection"] or
            output.exists()):
        raise ValueError("V100 frozen source or labels invalid")
    frozen = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in labels["frozen_models"]}
    model_root = root / "rebuttal_runs/LRKZ_EXACT_TRACE_TRAIN_V99"
    target_root = root / training["target_root"]
    rows = []
    torch.set_num_threads(4)
    for system, activations in training["systems"].items():
        label_path = label_root / system / "labels.npz"
        label_record = next(row for row in labels["systems"] if row["system"] == system)
        if (label_record["labels_sha256"] != sha(label_path) or
                label_record["exact_input_overlap"]):
            raise ValueError(f"V100 label provenance invalid: {system}")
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
            for variant in training["variants"]:
                for seed in training["seeds"]:
                    key = system, activation, variant, seed
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    locked = frozen[key]
                    if (metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
                            locked["checkpoint_sha256"] != sha(checkpoint_path) or
                            locked["metrics_sha256"] != sha(metric_path) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_or_holdout_used_for_training_or_selection"]):
                        raise ValueError(f"V100 model source changed: {key}")
                    index = seed + 1 if variant == "projector_random" else 0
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
                    if (variant == "allocation_uniform_exact" and
                            uniform_deviation >
                            training["uniform_realized_allocation_tolerance"]):
                        raise ValueError(f"V100 U inference not uniform: {key}")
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
                        raise ValueError(f"V100 nonfinite result: {key}")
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
                    print(f"V100 {system}/{activation}/{variant}/{seed} evaluated",
                          flush=True)
    if len(rows) != 63:
        raise ValueError("V100 incomplete H7 model matrix")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    summaries, paired = [], []
    for system, activations in training["systems"].items():
        for activation in activations:
            for seed in training["seeds"]:
                capacities = {lookup[(system, activation, variant, seed)]
                              ["stage_b_trainable_parameters"]
                              for variant in training["variants"]}
                if len(capacities) != 1:
                    raise ValueError(f"V100 unequal P/R/U capacity: {system}/{activation}")
                p = lookup[(system, activation, "physics_true", seed)]
                for variant in training["variants"][1:]:
                    control = lookup[(system, activation, variant, seed)]
                    paired.append({"system": system, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "control_minus_physical_residual":
                                       control["residual_mean"] - p["residual_mean"],
                                   "control_minus_physical_mse":
                                       control["mse_std"] - p["mse_std"]})
            for variant in training["variants"]:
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
    result = {"status": "LRKZ_V100_EXACT_TRACE_FAIR_CONTROL_NEW_HOLDOUT_COMPLETE",
              "systems": 3, "settings": 7, "models": 63,
              "rows": rows, "summaries": summaries, "paired": paired,
              "uniform_inference_exact": all(
                  row["uniform_inference_max_abs_deviation"] <=
                  training["uniform_realized_allocation_tolerance"]
                  for row in rows if row["variant"] == "allocation_uniform_exact"),
              "model_selection_used_holdout": False,
              "source_hashes": {"config": sha(config_path),
                                "training_audit": sha(audit_path),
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
