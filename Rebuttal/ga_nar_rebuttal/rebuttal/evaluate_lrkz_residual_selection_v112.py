"""Evaluate the complete V111 P/R/U matrix on untouched V112 labels."""

from __future__ import annotations

import argparse
import csv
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


VARIANTS = ("physics_true", "projector_random", "allocation_uniform_exact")


def evaluate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    cfg = json.loads(config_path.read_text())
    train_cfg_path = root / cfg["source_training_protocol"]
    train_cfg = json.loads(train_cfg_path.read_text())
    prior_cfg = json.loads((root / train_cfg["source_training_protocol"]).read_text())
    source = json.loads((root / prior_cfg["source_training_data_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_RESIDUAL_SELECTION_HOLDOUT_V112"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (cfg["protocol_id"] != "LRKZ_V112_MATCHED_RESIDUAL_SELECTION_FRESH_HOLDOUT" or
            labels["status"] != "LRKZ_V112_FRESH_PHYSICAL_LABELS_UNEVALUATED" or
            labels["models_frozen_before_labels"] != 63 or
            labels["source_hashes"]["config"] != sha(config_path) or
            cfg["test_used_for_model_selection"] or output.exists()):
        raise ValueError("V112 frozen-label protocol invalid")
    frozen = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in labels["frozen_models"]}
    model_root = root / cfg["source_model_root"]
    target_root = root / prior_cfg["target_root"]
    torch.set_num_threads(4)
    rows = []
    output.mkdir(parents=True)
    for system, activations in train_cfg["systems"].items():
        label_path = label_root / system / "labels.npz"
        label_row = next(row for row in labels["systems"] if row["system"] == system)
        if label_row["labels_sha256"] != sha(label_path) or label_row["exact_input_overlap"]:
            raise ValueError(f"V112 labels changed: {system}")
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
            for variant in VARIANTS:
                for seed in train_cfg["seeds"]:
                    key = system, activation, variant, seed
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "LRKZ_V111_MATCHED_VALIDATION_SELECTED_CHECKPOINT" or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_inputs_or_labels_used_for_selection"] or
                            frozen[key]["checkpoint_sha256"] != sha(checkpoint_path) or
                            frozen[key]["metrics_sha256"] != sha(metric_path)):
                        raise ValueError(f"V112 model changed: {key}")
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    model = CalibratedGANR(q.shape[1], y.shape[1],
                                           projectors[projector_index], activation,
                                           adapter_scale=prior_cfg["stage_b"]["adapter_scale"],
                                           allocation_temperature=1.0)
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    predictions, allocations = [], []
                    with torch.no_grad():
                        for start in range(0, len(x), 256):
                            pred, aux = model(torch.from_numpy(x[start:start + 256]).double(),
                                              return_aux=True)
                            predictions.append(pred.numpy())
                            allocations.append(aux["pi"].numpy())
                    pred = np.concatenate(predictions)
                    pi = np.concatenate(allocations)
                    uniform_deviation = float(np.max(np.abs(pi - .5)))
                    if (variant == "allocation_uniform_exact" and
                            uniform_deviation > prior_cfg["uniform_realized_allocation_tolerance"]):
                        raise ValueError(f"V112 U allocation not uniform: {key}")
                    physical = pred * norm["z_scale"] + norm["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty((len(q), int(norm["original_output_dimension"])))
                        full[:, norm["retained_output_indices"].astype(int)] = physical
                        full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
                        physical = full
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(pred).all() or not np.isfinite(residual).all():
                        raise ValueError(f"V112 nonfinite prediction: {key}")
                    vector_folder = output / system / activation / variant / str(seed)
                    vector_folder.mkdir(parents=True)
                    vector_path = vector_folder / "predictions.npz"
                    np.savez_compressed(vector_path, prediction_std=pred,
                                        physical_prediction=physical,
                                        physical_residuals=residual, predicted_pi=pi)
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "mse_std": float(np.mean((pred - y) ** 2)),
                                 "residual_mean": float(residual.mean()),
                                 "residual_p95": float(np.quantile(residual, .95)),
                                 "uniform_max_abs_deviation": uniform_deviation,
                                 "stage_b_trainable_parameters": metric["stage_b_trainable_parameters"],
                                 "selected_epoch": metric["selected_epoch"],
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "training_metrics_sha256": sha(metric_path),
                                 "labels_sha256": sha(label_path),
                                 "predictions_sha256": sha(vector_path)})
                    print(f"V112 {system}/{activation}/{variant}/{seed}", flush=True)
    if len(rows) != 63:
        raise ValueError("V112 model matrix incomplete")
    groups = []
    for system, activations in train_cfg["systems"].items():
        for activation in activations:
            part = {}
            for variant in VARIANTS:
                entries = [row for row in rows if row["system"] == system and
                           row["activation"] == activation and row["variant"] == variant]
                part[variant] = {
                    "mse_mean": statistics.mean(row["mse_std"] for row in entries),
                    "mse_sample_sd": statistics.stdev(row["mse_std"] for row in entries),
                    "residual_mean": statistics.mean(row["residual_mean"] for row in entries),
                    "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in entries),
                }
            p = part["physics_true"]
            gains = {variant: {metric: 100 * (part[variant][metric] - p[metric]) /
                               part[variant][metric]
                               for metric in ("mse_mean", "residual_mean")}
                     for variant in VARIANTS[1:]}
            groups.append({"system": system, "activation": activation,
                           "metrics": part, "p_gain_pct": gains})
    wins = {f"{metric}_vs_{variant}": sum(
        group["metrics"]["physics_true"][metric] < group["metrics"][variant][metric]
        for group in groups)
        for metric in ("mse_mean", "residual_mean") for variant in VARIANTS[1:]}
    report = {"status": "LRKZ_V112_MATCHED_RESIDUAL_SELECTION_NEW_HOLDOUT_COMPLETE",
              "systems": 3, "settings": 7, "models": 63,
              "rows": rows, "groups": groups, "setting_mean_wins": wins,
              "source_hashes": {"config": sha(config_path),
                                "training_config": sha(train_cfg_path),
                                "labels": sha(label_summary_path),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    table_path = root / "outputs/result_tables/lrkz_residual_selection_v112.md"
    lines = ["# LrKz V112: matched residual-selected P/R/exact-U on new test inputs", "",
             "All seven settings, three arms and three seeds are reported. Lower is better. "
             "V111 fine-tuned every V99 arm for 80 epochs and selected the lowest "
             "validation residual under the same MSE tolerance. V112 uses 1,000 new "
             "physical inputs per system after all checkpoints froze. This protocol "
             "was designed after V100 outcomes and remains separate from submitted H7.", "",
             "| Setting | P residual | R residual | exact U residual | P MSE | R MSE | exact U MSE |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group in groups:
        metrics = group["metrics"]
        label = group["system"] + "/" + group["activation"]
        residuals = [f"{metrics[variant]['residual_mean']:.4e}" for variant in VARIANTS]
        mses = [f"{metrics[variant]['mse_mean']:.4e}" for variant in VARIANTS]
        lines.append("| " + " | ".join([label, *residuals, *mses]) + " |")
    lines += ["", "Setting-mean wins for P: " + ", ".join(
        f"{key}={value}/7" for key, value in wins.items()), "",
        "All per-seed results and prediction vectors remain in V112 artifacts."]
    table_path.write_text("\n".join(lines) + "\n")
    seed_path = root / "outputs/result_tables/lrkz_residual_selection_v112_seeds.csv"
    with seed_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"],
                      "wins": report["setting_mean_wins"]}, indent=2))


if __name__ == "__main__":
    main()
