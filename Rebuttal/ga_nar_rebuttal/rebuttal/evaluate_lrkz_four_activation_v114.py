"""Evaluate all twelve P/R/exact-U activation settings on V114 labels."""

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


def evaluate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    cfg = json.loads(config_path.read_text())
    old = json.loads((root / cfg["source_original_training_protocol"]).read_text())
    new = json.loads((root / cfg["source_completion_training_protocol"]).read_text())
    source = json.loads((root / old["source_training_data_protocol"]).read_text())
    old_settings = {(system, activation) for system, acts in old["systems"].items()
                    for activation in acts}
    label_root = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_HOLDOUT_V114"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (cfg["protocol_id"] != "LRKZ_V114_THREE_SYSTEM_FOUR_ACTIVATION_EXACT_U_HOLDOUT" or
            labels["status"] != "LRKZ_V114_FRESH_FOUR_ACTIVATION_LABELS_UNEVALUATED" or
            labels["source_hashes"]["config"] != sha(config_path) or
            labels["models_frozen_before_labels"] != 108 or
            len(labels["frozen_models"]) != 108 or
            cfg["test_used_for_model_selection"] or output.exists()):
        raise ValueError("V114 frozen model or label protocol invalid")
    frozen = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in labels["frozen_models"]}
    target_root = root / old["target_root"]
    torch.set_num_threads(4)
    output.mkdir(parents=True)
    rows = []
    for system in cfg["systems"]:
        label_path = label_root / system / "labels.npz"
        label_row = next(row for row in labels["systems"] if row["system"] == system)
        if label_row["labels_sha256"] != sha(label_path) or label_row["exact_input_overlap"]:
            raise ValueError(f"V114 labels changed: {system}")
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
        for activation in cfg["activations"]:
            for variant in cfg["variants"]:
                for seed in cfg["seeds"]:
                    key = system, activation, variant, seed
                    model_root = root / cfg["original_model_root" if
                                            (system, activation) in old_settings else
                                            "completion_model_root"]
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            frozen[key]["checkpoint_sha256"] != sha(checkpoint_path) or
                            frozen[key]["metrics_sha256"] != sha(metric_path) or
                            metric["test_or_holdout_used_for_training_or_selection"]):
                        raise ValueError(f"V114 source model changed: {key}")
                    index = seed + 1 if variant == "projector_random" else 0
                    model = CalibratedGANR(q.shape[1], y.shape[1],
                                           projectors[index], activation,
                                           adapter_scale=old["stage_b"]["adapter_scale"],
                                           allocation_temperature=1.0)
                    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu",
                                                     weights_only=True)["state_dict"], strict=True)
                    model = model.double().eval()
                    prediction, allocations = [], []
                    with torch.no_grad():
                        for start in range(0, len(x), 256):
                            pred, aux = model(torch.from_numpy(x[start:start + 256]).double(),
                                              return_aux=True)
                            prediction.append(pred.numpy())
                            allocations.append(aux["pi"].numpy())
                    pred = np.concatenate(prediction)
                    pi = np.concatenate(allocations)
                    uniform_deviation = float(np.max(np.abs(pi - .5)))
                    if (variant == "allocation_uniform_exact" and
                            uniform_deviation > old["uniform_realized_allocation_tolerance"]):
                        raise ValueError(f"V114 U allocation not uniform: {key}")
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
                        raise ValueError(f"V114 nonfinite prediction: {key}")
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
                                 "source": "V99" if (system, activation) in old_settings else "V113",
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "training_metrics_sha256": sha(metric_path),
                                 "labels_sha256": sha(label_path),
                                 "predictions_sha256": sha(vector_path)})
                    print(f"V114 {system}/{activation}/{variant}/{seed}", flush=True)
    if len(rows) != 108:
        raise ValueError("V114 incomplete 12-setting matrix")
    groups = []
    for system in cfg["systems"]:
        for activation in cfg["activations"]:
            metrics = {}
            for variant in cfg["variants"]:
                part = [row for row in rows if row["system"] == system and
                        row["activation"] == activation and row["variant"] == variant]
                metrics[variant] = {
                    "mse_mean": statistics.mean(row["mse_std"] for row in part),
                    "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                    "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                    "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part),
                }
            p = metrics["physics_true"]
            gains = {variant: {metric: 100 * (metrics[variant][metric] - p[metric]) /
                               metrics[variant][metric]
                               for metric in ("mse_mean", "residual_mean")}
                     for variant in cfg["variants"][1:]}
            groups.append({"system": system, "activation": activation,
                           "metrics": metrics, "p_gain_pct": gains})
    wins = {f"{metric}_vs_{variant}": sum(
        group["metrics"]["physics_true"][metric] < group["metrics"][variant][metric]
        for group in groups)
        for metric in ("mse_mean", "residual_mean") for variant in cfg["variants"][1:]}
    report = {"status": "LRKZ_V114_FOUR_ACTIVATION_EXACT_U_NEW_HOLDOUT_COMPLETE",
              "systems": 3, "settings": 12, "models": 108,
              "rows": rows, "groups": groups, "setting_mean_wins": wins,
              "source_hashes": {"config": sha(config_path),
                                "old_training": sha(root / cfg["source_original_training_protocol"]),
                                "new_training": sha(root / cfg["source_completion_training_protocol"]),
                                "labels": sha(label_summary_path),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    table_path = root / "outputs/result_tables/lrkz_four_activation_exact_u_v114.md"
    lines = ["# LrKz V114: common four-activation P/R/exact-U matrix", "",
             "Three systems x ReLU/GELU/Softplus/SwiGLU x P/R/exact U x three seeds. "
             "All rows use one new physical test set per system (1,000 inputs), generated "
             "after all 108 checkpoints froze. Seven original V99 settings and five "
             "sequential V113 completions use the same training algorithm and budget. "
             "This expansion was designed after V112 and is exploratory; lower is better.", "",
             "| System / activation | P residual | R residual | exact U residual | P MSE | R MSE | exact U MSE |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group in groups:
        metrics = group["metrics"]
        values = [f"{metrics[variant][metric]:.4e}"
                  for metric in ("residual_mean", "mse_mean")
                  for variant in cfg["variants"]]
        lines.append("| " + " | ".join([
            group["system"] + "/" + group["activation"], *values]) + " |")
    lines += ["", "P setting-mean wins: " + ", ".join(
        f"{key}={value}/12" for key, value in wins.items()), "",
        "The 108-row CSV and prediction vectors retain all unfavorable cells."]
    table_path.write_text("\n".join(lines) + "\n")
    seed_path = root / "outputs/result_tables/lrkz_four_activation_exact_u_v114_seeds.csv"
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
