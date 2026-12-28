"""Evaluate all 360 frozen P/R/U models on the common V85 holdout."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.evaluate_lrkz_common_grid_v80 import create_model, source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system
from rebuttal.lrkz_four_activation_sources_v85 import model_sources
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def evaluate(workspace: Path, root: Path, config_path: Path,
             output: Path) -> dict:
    config = json.loads(config_path.read_text())
    common = json.loads((root / config["source_v80_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_HOLDOUT_V85"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_TEN_SYSTEM_FOUR_ACTIVATION_GRID_V85" or
            labels["status"] != "LRKZ_V85_TEN_SYSTEM_FRESH_FOUR_ACTIVATION_LABELS_UNEVALUATED" or
            labels["source_hashes"]["config"] != sha(config_path) or
            labels["models_frozen_before_label_generation"] != 360 or
            len(labels["frozen_models"]) != 360 or
            config["activations"] != ["relu", "gelu", "softplus", "swiglu"] or
            config["test_or_holdout_used_for_training_or_selection"] or
            not config["all_systems_activations_arms_and_seeds_reported"]):
        raise ValueError("V85 frozen source/label matrix invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    frozen = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in labels["frozen_models"]}
    if len(frozen) != 360:
        raise ValueError("V85 duplicate frozen model keys")
    original = json.loads((root / common["source_v70_protocol"]).read_text())
    rows = []
    torch.set_num_threads(4)
    for system in config["systems"]:
        physics = load_system(root, common, system)
        label_path = label_root / system / "labels.npz"
        record = next(row for row in labels["systems"] if row["system"] == system)
        if (record["labels_sha256"] != sha(label_path) or
                record["exact_input_overlap"] or
                record["count"] != config["test_count_per_system"]):
            raise ValueError(f"V85 physical label changed: {system}")
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        norm, projectors, spec, dataset_path, geometry_path = source_data(
            workspace, root, common, system)
        x = ((q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
        z_target = (z[:, norm["retained_output_indices"].astype(int)]
                    if system == "ieee118_acpf" else z)
        y = ((z_target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        for _, activation, variant, seed, cohort, folder in (
                item for item in model_sources(root, config) if item[0] == system):
            metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
            metric = json.loads(metric_path.read_text())
            key = system, activation, variant, seed
            locked = frozen[key]
            if (locked["cohort"] != cohort or
                    locked["checkpoint_sha256"] != sha(checkpoint_path) or
                    locked["metrics_sha256"] != sha(metric_path) or
                    metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                    metric["source_hashes"].get("dataset", metric["source_hashes"].get(
                        "train_val_data")) != sha(dataset_path) or
                    metric["source_hashes"].get("geometry", metric["source_hashes"].get(
                        "targets")) != sha(geometry_path) or
                    metric["test_or_holdout_used_for_training_or_selection"]):
                raise ValueError(f"V85 frozen model changed: {folder}")
            projector_index = seed + 1 if variant == "projector_random" else 0
            model = create_model(q.shape[1], y.shape[1],
                                 projectors[projector_index], activation,
                                 spec, original, system)
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    model(torch.from_numpy(x[start:start + 128]).double()).numpy()
                    for start in range(0, len(x), 128)])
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
                raise ValueError(f"V85 nonfinite prediction: {folder}")
            vector_folder = output / system / activation / variant / str(seed)
            vector_folder.mkdir(parents=True)
            vector_path = vector_folder / "predictions.npz"
            np.savez_compressed(vector_path, prediction_std=prediction,
                                physical_prediction=physical,
                                physical_residuals=residual)
            rows.append({"system": system, "activation": activation,
                         "variant": variant, "seed": seed, "cohort": cohort,
                         "holdout_count": len(q),
                         "residual_mean": float(residual.mean()),
                         "mse_std": float(np.mean((prediction - y) ** 2)),
                         "trainable_parameters": metric["trainable_parameters"],
                         "training_epochs": metric["epochs_completed"],
                         "checkpoint_sha256": sha(checkpoint_path),
                         "metrics_sha256": sha(metric_path),
                         "labels_sha256": sha(label_path),
                         "vector_sha256": sha(vector_path)})
            print(f"V85 {system}/{activation}/{variant}/{seed} evaluated", flush=True)
    if len(rows) != 360:
        raise ValueError("V85 incomplete four-activation matrix")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    setting_summaries, system_summaries = [], []
    for system in config["systems"]:
        for activation in config["activations"]:
            for seed in config["seeds"]:
                capacity = {lookup[(system, activation, variant, seed)]["trainable_parameters"]
                            for variant in config["variants"]}
                budget = {lookup[(system, activation, variant, seed)]["training_epochs"]
                          for variant in config["variants"]}
                if len(capacity) != 1 or len(budget) != 1:
                    raise ValueError(f"V85 unequal arm capacity/budget: {system}/{activation}")
            for variant in config["variants"]:
                part = [lookup[(system, activation, variant, seed)]
                        for seed in config["seeds"]]
                setting_summaries.append({"system": system,
                                          "activation": activation,
                                          "variant": variant,
                                          "seed_count": 3,
                                          "residual_mean": statistics.mean(
                                              row["residual_mean"] for row in part),
                                          "residual_sample_sd": statistics.stdev(
                                              row["residual_mean"] for row in part),
                                          "mse_mean": statistics.mean(
                                              row["mse_std"] for row in part),
                                          "mse_sample_sd": statistics.stdev(
                                              row["mse_std"] for row in part)})
        aggregate = {}
        for variant in config["variants"]:
            part = [row for row in setting_summaries if
                    row["system"] == system and row["variant"] == variant]
            aggregate[variant] = {
                "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                "mse_mean": statistics.mean(row["mse_mean"] for row in part)}
        p = aggregate["physics_true"]["residual_mean"]
        best = min(aggregate["projector_random"]["residual_mean"],
                   aggregate["allocation_uniform"]["residual_mean"])
        system_summaries.append({"system": system,
                                 "activations": config["activations"],
                                 "seed_count_per_activation": 3,
                                 "by_variant": aggregate,
                                 "physical_gain_vs_best_control_pct":
                                     100 * (best - p) / best})
    report = {"status": "LRKZ_V85_TEN_SYSTEM_FOUR_ACTIVATION_HOLDOUT_COMPLETE",
              "systems": 10, "activations": config["activations"],
              "settings": 40, "models": 360,
              "rows": rows, "setting_summaries": setting_summaries,
              "system_summaries": system_summaries,
              "model_selection_used_holdout": False,
              "all_systems_activations_arms_and_seeds_reported": True,
              "source_hashes": {"config": sha(config_path),
                                "label_summary": sha(label_summary_path),
                                "evaluator": sha(Path(__file__))}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
