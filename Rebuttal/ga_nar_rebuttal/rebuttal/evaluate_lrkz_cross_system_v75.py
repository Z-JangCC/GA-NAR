"""Evaluate the complete 72-model V74 matrix on fresh V75 labels."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.build_lrkz_cross_system_data_v74 import load_system, sha
from rebuttal.model_v69 import CalibratedGANR


def evaluate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    audit_path = root / "audits/lrkz_cross_system_v74_training_verification.json"
    audit = json.loads(audit_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_HOLDOUT_V75"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_FOUR_SYSTEM_PHYSICAL_ORIGIN_EXTENSION_V74" or
            audit["status"] != "PASS_LRKZ_V74_72_MATCHED_CROSS_SYSTEM_CHECKPOINTS" or
            labels["status"] != "LRKZ_V75_FOUR_NEW_SYSTEM_HOLDOUTS_UNEVALUATED" or
            labels["model_count_frozen_before_labels"] != 72 or
            labels["source_hashes"]["config"] != sha(config_path) or
            labels["source_hashes"]["training_audit"] != sha(audit_path) or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("V75 frozen model/label sources invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    model_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_TRAIN_V74"
    data_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_DATA_V74"
    geometry_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_GEOMETRY_V74"
    torch.set_num_threads(4)
    rows = []
    for system_name in config["systems"]:
        label_path = label_root / system_name / "labels.npz"
        label_manifest = next(row for row in labels["systems"] if row["system"] == system_name)
        if (label_manifest["labels_sha256"] != sha(label_path) or
                label_manifest["exact_overlap_prior_inputs"]):
            raise ValueError(f"V75 label mismatch: {system_name}")
        with np.load(label_path, allow_pickle=False) as labels_file:
            q, z = labels_file["q"], labels_file["z"]
        data_path = data_root / system_name / "train_val.npz"
        with np.load(data_path, allow_pickle=False) as data:
            q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                               ("q_mean", "q_scale", "z_mean", "z_scale"))
        geometry_path = geometry_root / system_name / "targets.npz"
        with np.load(geometry_path, allow_pickle=False) as geometry:
            projectors = geometry["projectors"]
        x = ((q - q_mean) / q_scale).astype(np.float32)
        y = ((z - z_mean) / z_scale).astype(np.float32)
        system = load_system(root, config, system_name)
        spec = config["model"]
        for activation in config["activations"]:
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / system_name / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "LRKZ_V74_MATCHED_TRAIN_VALIDATION_CHECKPOINT" or
                            metric["source_hashes"]["config"] != sha(config_path) or
                            metric["source_hashes"]["train_val_data"] != sha(data_path) or
                            metric["source_hashes"]["geometry"] != sha(geometry_path) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_or_holdout_used_for_training_or_selection"]):
                        raise ValueError(f"V75 checkpoint provenance mismatch: {folder}")
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    model = CalibratedGANR(
                        q.shape[1], z.shape[1], projectors[projector_index], activation,
                        hidden_dim=spec["hidden_dim"], ff_width=spec["ff_width"],
                        layers=spec["layers"], adapter_dim=spec["adapter_dim"],
                        controller_dim=spec["controller_dim"],
                        adapter_rank=spec["adapter_rank"],
                        adapter_scale=spec["adapter_scale"],
                        allocation_temperature=spec["allocation_temperature"])
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    with torch.no_grad():
                        prediction = np.concatenate([
                            model(torch.from_numpy(x[start:start + 128]).double()).numpy()
                            for start in range(0, len(x), 128)])
                    physical = prediction * z_scale + z_mean
                    residual = np.asarray([
                        np.linalg.norm(system.residual(state, parameter)) /
                        math.sqrt(system.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
                        raise ValueError(f"V75 nonfinite prediction: {folder}")
                    vector_folder = output / system_name / activation / variant / str(seed)
                    vector_folder.mkdir(parents=True)
                    vector_path = vector_folder / "predictions.npz"
                    np.savez_compressed(vector_path, prediction_std=prediction,
                                        physical_prediction=physical,
                                        physical_residuals=residual)
                    rows.append({"system": system_name, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "holdout_count": len(q),
                                 "mse_std": float(np.mean((prediction - y) ** 2)),
                                 "residual_mean": float(residual.mean()),
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"],
                                 "trainable_parameters": metric["trainable_parameters"],
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "training_metrics_sha256": sha(metric_path),
                                 "labels_sha256": sha(label_path),
                                 "prediction_vectors_sha256": sha(vector_path)})
                    print(f"V75 {system_name}/{activation}/{variant}/{seed} evaluated", flush=True)
    if len(rows) != 72:
        raise ValueError("V75 complete model matrix missing")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    summaries, paired = [], []
    for system_name in config["systems"]:
        for activation in config["activations"]:
            for seed in config["seeds"]:
                capacities = {lookup[(system_name, activation, variant, seed)]["trainable_parameters"]
                              for variant in config["variants"]}
                if len(capacities) != 1:
                    raise ValueError("V75 unequal capacity within setting")
                physical = lookup[(system_name, activation, "physics_true", seed)]
                for variant in config["variants"][1:]:
                    control = lookup[(system_name, activation, variant, seed)]
                    paired.append({"system": system_name, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "control_minus_physical_residual":
                                       control["residual_mean"] - physical["residual_mean"],
                                   "control_minus_physical_mse":
                                       control["mse_std"] - physical["mse_std"]})
            for variant in config["variants"]:
                part = [lookup[(system_name, activation, variant, seed)]
                        for seed in config["seeds"]]
                summaries.append({"system": system_name, "activation": activation,
                                  "variant": variant, "seed_count": 3,
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part),
                                  "mse_mean": statistics.mean(row["mse_std"] for row in part),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part)})
    report = {"status": "LRKZ_V75_FOUR_SYSTEM_THREE_ARM_FRESH_HOLDOUT_COMPLETE",
              "systems": 4, "settings": 8, "models": 72,
              "paired_rows": len(paired), "rows": rows,
              "summaries": summaries, "paired": paired,
              "model_selection_used_holdout": False,
              "all_settings_arms_and_seeds_reported": True,
              "source_hashes": {"config": sha(config_path),
                                "training_audit": sha(audit_path),
                                "label_summary": sha(label_summary_path),
                                "evaluator": sha(Path(__file__))}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
