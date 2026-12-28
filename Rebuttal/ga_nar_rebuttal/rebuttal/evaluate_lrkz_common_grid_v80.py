"""Evaluate the complete ten-system common-activation P/R/U grid."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.generate_lrkz_common_grid_v80 import (
    load_system, model_sources, source_family,
)
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def source_data(workspace: Path, root: Path, config: dict, system: str):
    family = source_family(config, system)
    if family == "original":
        protocol = json.loads((root / config["source_original_protocol"]).read_text())
        dataset_path, geometry_path, _ = source_paths(workspace, root, protocol, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            norm = {key: data[key] for key in data.files}
        model_spec = None
    elif family == "v74":
        protocol = json.loads((root / config["source_v74_protocol"]).read_text())
        dataset_path = (root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_DATA_V74" /
                        system / "train_val.npz")
        geometry_path = (root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_GEOMETRY_V74" /
                         system / "targets.npz")
        with np.load(dataset_path, allow_pickle=False) as data:
            norm = {key: data[key] for key in
                    ("q_mean", "q_scale", "z_mean", "z_scale")}
        model_spec = protocol["model"]
    else:
        protocol = json.loads((root / config["source_v76_protocol"]).read_text())
        dataset_path = (root / "rebuttal_runs/LRKZ_NEW_DOMAINS_DATA_V76" /
                        system / "train_val.npz")
        geometry_path = (root / "rebuttal_runs/LRKZ_NEW_DOMAINS_GEOMETRY_V76" /
                         system / "targets.npz")
        with np.load(dataset_path, allow_pickle=False) as data:
            norm = {key: data[key] for key in
                    ("q_mean", "q_scale", "z_mean", "z_scale")}
        model_spec = protocol["model"]
    with np.load(geometry_path, allow_pickle=False) as geometry:
        projectors = geometry["projectors"]
    return norm, projectors, model_spec, dataset_path, geometry_path


def create_model(input_dim: int, output_dim: int, projector: np.ndarray,
                 activation: str, spec: dict | None, original: dict,
                 system: str) -> CalibratedGANR:
    if spec is None:
        return CalibratedGANR(
            input_dim, output_dim, projector, activation,
            adapter_scale=original["adapter_scale"],
            allocation_temperature=original["initial_temperature_by_system"][system],
        )
    return CalibratedGANR(
        input_dim, output_dim, projector, activation,
        hidden_dim=spec["hidden_dim"], ff_width=spec["ff_width"],
        layers=spec["layers"], adapter_dim=spec["adapter_dim"],
        controller_dim=spec["controller_dim"],
        adapter_rank=spec["adapter_rank"], adapter_scale=spec["adapter_scale"],
        allocation_temperature=spec["allocation_temperature"],
    )


def evaluate(workspace: Path, root: Path, config_path: Path,
             output: Path) -> dict:
    config = json.loads(config_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_TEN_SYSTEM_HOLDOUT_V80"
    label_summary_path = label_root / "summary.json"
    label_summary = json.loads(label_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_TEN_SYSTEM_COMMON_GELU_SOFTPLUS_V80" or
            label_summary["status"] != "LRKZ_V80_TEN_SYSTEM_FRESH_LABELS_UNEVALUATED" or
            label_summary["source_hashes"]["config"] != sha(config_path) or
            label_summary["models_frozen_before_test_generation"] != 180 or
            len(label_summary["frozen_models"]) != 180 or
            config["test_or_holdout_used_for_training_or_selection"] or
            not config["all_systems_activations_arms_and_seeds_reported"]):
        raise ValueError("V80 frozen model/label matrix incomplete")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    frozen = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in label_summary["frozen_models"]}
    if len(frozen) != 180:
        raise ValueError("V80 duplicate frozen model keys")
    original = json.loads((root / config["source_v70_protocol"]).read_text())
    torch.set_num_threads(4)
    rows = []
    for system in config["systems"]:
        physics = load_system(root, config, system)
        label_path = label_root / system / "labels.npz"
        label_record = next(row for row in label_summary["systems"]
                            if row["system"] == system)
        if (label_record["labels_sha256"] != sha(label_path) or
                label_record["exact_input_overlap"] or
                label_record["count"] != config["test_count_per_system"]):
            raise ValueError(f"V80 test-label provenance mismatch: {system}")
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        norm, projectors, spec, dataset_path, geometry_path = source_data(
            workspace, root, config, system)
        x = ((q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
        z_target = (z[:, norm["retained_output_indices"].astype(int)]
                    if system == "ieee118_acpf" else z)
        y = ((z_target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        system_sources = [entry for entry in model_sources(root, config)
                          if entry[0] == system]
        for _, activation, variant, seed, cohort, folder in system_sources:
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
                    metric["source_hashes"].get("targets", metric["source_hashes"].get(
                        "geometry")) != sha(geometry_path) or
                    metric["test_or_holdout_used_for_training_or_selection"]):
                raise ValueError(f"V80 model differs from frozen source: {folder}")
            projector_index = seed + 1 if variant == "projector_random" else 0
            model = create_model(q.shape[1], y.shape[1],
                                 projectors[projector_index], activation, spec,
                                 original, system)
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
                raise ValueError(f"V80 nonfinite prediction: {folder}")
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
            print(f"V80 {system}/{activation}/{variant}/{seed} evaluated", flush=True)
    if len(rows) != 180:
        raise ValueError("V80 incomplete ten-system model matrix")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    setting_summaries, system_summaries = [], []
    for system in config["systems"]:
        for activation in config["activations"]:
            for seed in config["seeds"]:
                capacities = {lookup[(system, activation, variant, seed)]["trainable_parameters"]
                              for variant in config["variants"]}
                budgets = {lookup[(system, activation, variant, seed)]["training_epochs"]
                           for variant in config["variants"]}
                if len(capacities) != 1 or len(budgets) != 1:
                    raise ValueError(f"V80 unequal capacity or training within setting: {system}/{activation}")
            for variant in config["variants"]:
                part = [lookup[(system, activation, variant, seed)]
                        for seed in config["seeds"]]
                setting_summaries.append({"system": system,
                                          "activation": activation,
                                          "variant": variant,
                                          "seed_count": len(part),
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
            selected = [row for row in setting_summaries if
                        row["system"] == system and row["variant"] == variant]
            aggregate[variant] = {
                "residual_mean": statistics.mean(row["residual_mean"] for row in selected),
                "mse_mean": statistics.mean(row["mse_mean"] for row in selected),
            }
        p = aggregate["physics_true"]["residual_mean"]
        best_control = min(aggregate["projector_random"]["residual_mean"],
                           aggregate["allocation_uniform"]["residual_mean"])
        system_summaries.append({"system": system,
                                 "activations": config["activations"],
                                 "seed_count_per_activation": 3,
                                 "by_variant": aggregate,
                                 "physical_gain_vs_best_control_pct":
                                     100 * (best_control - p) / best_control})
    report = {"status": "LRKZ_V80_TEN_SYSTEM_COMMON_GRID_HOLDOUT_COMPLETE",
              "systems": 10, "activations": config["activations"],
              "settings": 20, "models": 180,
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
    print(json.dumps({"status": report["status"], "models": report["models"],
                      "systems": report["systems"]}, indent=2))


if __name__ == "__main__":
    main()
