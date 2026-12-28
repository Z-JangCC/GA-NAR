"""Verify all 144 added ReLU/SwiGLU checkpoints before V85 testing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.evaluate_lrkz_common_grid_v80 import source_data
from rebuttal.generate_lrkz_common_grid_v80 import source_family
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def verify(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    common_path = root / config["source_common_grid"]
    common = json.loads(common_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_RELU_SWIGLU_TRAIN_V84"
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    expected = {
        "source_v70_training_audit": ("PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS", 63),
        "source_v74_training_audit": ("PASS_LRKZ_V74_72_MATCHED_CROSS_SYSTEM_CHECKPOINTS", 72),
        "source_v76_training_audit": ("PASS_LRKZ_V76_54_MATCHED_NEW_DOMAIN_CHECKPOINTS", 54),
    }
    if (config["protocol_id"] != "LRKZ_TEN_SYSTEM_RELU_SWIGLU_COMPLETION_V84" or
            config["status"] != "FROZEN_BEFORE_V84_TRAINING_AND_V85_HOLDOUT" or
            launch["status"] != "LRKZ_V84_144_RELU_SWIGLU_TRAININGS_COMPLETE" or
            launch["passed_jobs"] != 144 or launch["failed_jobs"] or
            launch["source_hashes"]["config"] != sha(config_path) or
            launch["source_hashes"]["runner"] != sha(
                root / "rebuttal/train_lrkz_relu_swiglu_v84.py") or
            config["common_activations"] != ["relu", "gelu", "softplus", "swiglu"]):
        raise ValueError("V84 144-model launch/config incomplete")
    for key, (status, count) in expected.items():
        audit = json.loads((root / config[key]).read_text())
        if audit["status"] != status or audit["models"] != count:
            raise ValueError(f"V84 source family audit invalid: {key}")
    missing = {**config["missing_original_settings"],
               **config["missing_extension_settings"]}
    rows = []
    for system, activations in missing.items():
        family = source_family(common, system)
        _, projectors, _, dataset_path, geometry_path = source_data(
            workspace, root, common, system)
        for activation in activations:
            capacities, budgets = set(), set()
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    hashes = metric["source_hashes"]
                    if (metric["status"] != "LRKZ_V84_FOUR_ACTIVATION_COMPLETION_CHECKPOINT" or
                            (metric["system"], metric["activation"], metric["variant"],
                             metric["seed"], metric["family"]) !=
                            (system, activation, variant, seed, family) or
                            metric["epochs_completed"] != (400 if family == "original" else 250) or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            hashes["config"] != sha(config_path) or
                            hashes["common_protocol"] != sha(common_path) or
                            hashes["dataset"] != sha(dataset_path) or
                            hashes["geometry"] != sha(geometry_path) or
                            hashes["model_v68"] != sha(root / "rebuttal/model_v68.py") or
                            hashes["model_v69"] != sha(root / "rebuttal/model_v69.py") or
                            hashes["training_code"] != sha(root / "rebuttal/train_lrkz_relu_swiglu_v84.py") or
                            hashes["checkpoint"] != sha(checkpoint_path)):
                        raise ValueError(f"V84 checkpoint/source mismatch: {folder}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    if (payload["protocol_id"] != config["protocol_id"] or
                            not np.allclose(payload["state_dict"]["projector"].numpy(),
                                            projectors[projector_index], atol=1e-6, rtol=0)):
                        raise ValueError(f"V84 wrong projector: {folder}")
                    capacities.add(metric["trainable_parameters"])
                    budgets.add(metric["epochs_completed"])
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "family": family,
                                 "parameters": metric["trainable_parameters"],
                                 "epochs_completed": metric["epochs_completed"],
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"],
                                 "checkpoint_sha256": hashes["checkpoint"],
                                 "metrics_sha256": sha(metric_path)})
            if len(capacities) != 1 or len(budgets) != 1:
                raise ValueError(f"V84 unequal arm budget/capacity: {system}/{activation}")
    if len(rows) != 144:
        raise ValueError("V84 incomplete 144-model matrix")
    result = {"status": "PASS_LRKZ_V84_144_MATCHED_RELU_SWIGLU_CHECKPOINTS",
              "models": 144, "added_settings": 16,
              "common_activations": config["common_activations"],
              "test_or_holdout_used": False, "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "launch": sha(launch_path),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve(),
                    args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
