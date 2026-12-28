"""Verify all 27 new common-activation checkpoints before V80 labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def verify(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    source_path = root / config["source_protocol"]
    source = json.loads(source_path.read_text())
    reference_path = root / config["matched_training_reference"]
    reference = json.loads(reference_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_COMMON_ACTIVATION_TRAIN_V79"
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    v70_audit_path = root / "audits/lrkz_calibrated_full_v70_training_verification.json"
    v70_audit = json.loads(v70_audit_path.read_text())
    if (config["protocol_id"] != "LRKZ_COMMON_GELU_SOFTPLUS_COMPLETION_V79" or
            config["status"] != "FROZEN_BEFORE_V79_TRAINING_AND_V80_HOLDOUT" or
            launch["status"] != "LRKZ_V79_27_COMMON_ACTIVATION_TRAININGS_COMPLETE" or
            launch["passed_jobs"] != 27 or launch["failed_jobs"] or
            launch["source_hashes"]["config"] != sha(config_path) or
            launch["source_hashes"]["runner"] != sha(
                root / "rebuttal/train_lrkz_common_activation_v79.py") or
            v70_audit["status"] != "PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS" or
            v70_audit["models"] != 63 or
            v70_audit["source_hashes"]["config"] != sha(reference_path)):
        raise ValueError("V79/V70 frozen training matrix incomplete")
    rows = []
    for system, activations in config["systems"].items():
        dataset_path, target_path, _ = source_paths(workspace, root, source, system)
        with np.load(target_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
        for activation in activations:
            capacities = set()
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    hashes = metric["source_hashes"]
                    if (metric["status"] != "LRKZ_V79_COMMON_ACTIVATION_VALIDATION_CHECKPOINT" or
                            (metric["system"], metric["activation"], metric["variant"],
                             metric["seed"]) != (system, activation, variant, seed) or
                            metric["epochs_completed"] != reference["epochs"] or
                            not 0 <= metric["best_epoch"] < reference["epochs"] or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            hashes["config"] != sha(config_path) or
                            hashes["reference"] != sha(reference_path) or
                            hashes["source_protocol"] != sha(source_path) or
                            hashes["dataset"] != sha(dataset_path) or
                            hashes["targets"] != sha(target_path) or
                            hashes["model_v68"] != sha(root / "rebuttal/model_v68.py") or
                            hashes["model_v69"] != sha(root / "rebuttal/model_v69.py") or
                            hashes["runner"] != sha(root / "rebuttal/train_lrkz_common_activation_v79.py") or
                            hashes["checkpoint"] != sha(checkpoint_path)):
                        raise ValueError(f"V79 checkpoint mismatch: {folder}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    if (payload["protocol_id"] != config["protocol_id"] or
                            not np.allclose(payload["state_dict"]["projector"].numpy(),
                                            projectors[projector_index], atol=1e-6, rtol=0)):
                        raise ValueError(f"V79 checkpoint projector mismatch: {folder}")
                    capacities.add(metric["trainable_parameters"])
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "parameters": metric["trainable_parameters"],
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"],
                                 "checkpoint_sha256": hashes["checkpoint"],
                                 "metrics_sha256": sha(metric_path)})
            if len(capacities) != 1:
                raise ValueError(f"V79 unequal arm capacity: {system}/{activation}")
            previous = [row for row in v70_audit["rows"] if
                        row["system"] == system and
                        row["activation"] in ("gelu", "softplus") and
                        row["activation"] != activation]
            if previous and {row["parameters"] for row in previous} != capacities:
                raise ValueError(f"V79 capacity differs from V70: {system}")
    if len(rows) != 27:
        raise ValueError("V79 expected 27 checkpoints")
    report = {"status": "PASS_LRKZ_V79_27_MATCHED_COMMON_ACTIVATION_CHECKPOINTS",
              "models": 27, "completed_original_system_grid_models": 54,
              "common_activations": ["gelu", "softplus"],
              "test_or_holdout_used": False, "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "launch": sha(launch_path),
                                "v70_training_audit": sha(v70_audit_path),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace.resolve(), args.root.resolve(),
                    args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
