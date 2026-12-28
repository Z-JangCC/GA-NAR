"""Verify every matched V74 checkpoint before fresh test labels exist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.build_lrkz_cross_system_data_v74 import sha


def verify(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_TRAIN_V74"
    data_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_DATA_V74"
    geometry_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_GEOMETRY_V74"
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (config["protocol_id"] != "LRKZ_FOUR_SYSTEM_PHYSICAL_ORIGIN_EXTENSION_V74" or
            launch["status"] != "LRKZ_V74_ALL_CROSS_SYSTEM_TRAININGS_COMPLETE" or
            launch["passed_jobs"] != 72 or launch["failed_jobs"] or
            launch["source_hashes"]["config"] != sha(config_path) or
            launch["source_hashes"]["runner"] != sha(root / "rebuttal/train_lrkz_cross_system_v74.py")):
        raise ValueError("V74 launch matrix incomplete or changed")
    rows = []
    for system in config["systems"]:
        data_path = data_root / system / "train_val.npz"
        geometry_path = geometry_root / system / "targets.npz"
        geometry_manifest_path = geometry_root / system / "manifest.json"
        geometry_manifest = json.loads(geometry_manifest_path.read_text())
        if (geometry_manifest["status"] != "LRKZ_V74_TRAIN_ONLY_GEOMETRY_NUMERIC_GATE_PASS" or
                geometry_manifest["source_hashes"]["targets"] != sha(geometry_path) or
                geometry_manifest["source_hashes"]["train_val_data"] != sha(data_path)):
            raise ValueError(f"V74 geometry gate invalid: {system}")
        with np.load(geometry_path, allow_pickle=False) as geometry:
            projectors = geometry["projectors"]
            rank = int(geometry["rank"])
        if projectors.shape[0] != 4 or any(
                abs(float(np.trace(projector)) - rank) > 1e-8 for projector in projectors):
            raise ValueError(f"V74 projector ranks mismatch: {system}")
        for activation in config["activations"]:
            capacities = set()
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    hashes = metric["source_hashes"]
                    if (metric["status"] != "LRKZ_V74_MATCHED_TRAIN_VALIDATION_CHECKPOINT" or
                            (metric["system"], metric["activation"], metric["variant"], metric["seed"]) !=
                            (system, activation, variant, seed) or
                            metric["epochs_completed"] != config["training"]["epochs"] or
                            not 0 <= metric["best_epoch"] < metric["epochs_completed"] or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            hashes["config"] != sha(config_path) or
                            hashes["train_val_data"] != sha(data_path) or
                            hashes["geometry"] != sha(geometry_path) or
                            hashes["geometry_manifest"] != sha(geometry_manifest_path) or
                            hashes["model_v68"] != sha(root / "rebuttal/model_v68.py") or
                            hashes["model_v69"] != sha(root / "rebuttal/model_v69.py") or
                            hashes["runner"] != sha(root / "rebuttal/train_lrkz_cross_system_v74.py") or
                            hashes["checkpoint"] != sha(checkpoint_path)):
                        raise ValueError(f"V74 training source mismatch: {folder}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    if (payload["protocol_id"] != config["protocol_id"] or
                            not np.allclose(payload["state_dict"]["projector"].numpy(),
                                            projectors[projector_index], atol=1e-6, rtol=0)):
                        raise ValueError(f"V74 wrong projector in checkpoint: {folder}")
                    capacities.add(metric["trainable_parameters"])
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "parameters": metric["trainable_parameters"],
                                 "checkpoint_sha256": hashes["checkpoint"],
                                 "metrics_sha256": sha(metric_path),
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"]})
            if len(capacities) != 1:
                raise ValueError(f"V74 unequal arm capacity: {system}/{activation}")
    if len(rows) != 72:
        raise ValueError("V74 72-model matrix incomplete")
    report = {"status": "PASS_LRKZ_V74_72_MATCHED_CROSS_SYSTEM_CHECKPOINTS",
              "systems": 4, "settings": 8, "models": 72,
              "all_numeric_gates_pass": True,
              "same_capacity_budget_and_validation_rule_within_setting": True,
              "test_or_holdout_used": False, "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "launch": sha(launch_path), "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
