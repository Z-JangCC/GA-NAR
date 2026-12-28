"""Independently verify all V70 selected models before new labels exist."""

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
    source = json.loads((root / config["source_protocol"]).read_text())
    run_root = root / "rebuttal_runs/LRKZ_CALIBRATED_FULL_TRAIN_V70"
    launch_path = run_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_CALIBRATED_GANR_THREE_ARM_FULL_V70" or
            launch["status"] != "LRKZ_V70_ALL_TRAININGS_COMPLETE" or
            launch["passed_jobs"] != 63 or launch["failed_jobs"] or
            launch["config_sha256"] != sha(config_path) or
            launch["runner_sha256"] != sha(root / "rebuttal/run_lrkz_calibrated_full_v70.py")):
        raise ValueError("V70 launch matrix incomplete")
    rows = []
    for system, activations in config["systems"].items():
        dataset_path, target_path, _ = source_paths(workspace, root, source, system)
        with np.load(target_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
        for activation in activations:
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = run_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    hashes = metric["source_hashes"]
                    if (metric["status"] != "LRKZ_V70_FROZEN_VALIDATION_SELECTED_CHECKPOINT" or
                            (metric["system"], metric["activation"], metric["variant"], metric["seed"]) !=
                            (system, activation, variant, seed) or
                            metric["epochs_completed"] != 400 or
                            not 0 <= metric["best_epoch"] < 400 or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            hashes["config"] != sha(config_path) or
                            hashes["dataset"] != sha(dataset_path) or
                            hashes["targets"] != sha(target_path) or
                            hashes["model_v68"] != sha(root / "rebuttal/model_v68.py") or
                            hashes["model_v69"] != sha(root / "rebuttal/model_v69.py") or
                            hashes["runner"] != sha(root / "rebuttal/run_lrkz_calibrated_full_v70.py") or
                            hashes["checkpoint"] != sha(checkpoint_path)):
                        raise ValueError(f"V70 source or checkpoint mismatch: {folder}")
                    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    if (checkpoint["protocol_id"] != config["protocol_id"] or
                            (checkpoint["system"], checkpoint["activation"],
                             checkpoint["variant"], checkpoint["seed"]) !=
                            (system, activation, variant, seed) or
                            not np.allclose(checkpoint["state_dict"]["projector"].numpy(),
                                            projectors[projector_index], atol=1e-6, rtol=0) or
                            "log_allocation_temperature" not in checkpoint["state_dict"]):
                        raise ValueError(f"V70 wrong model or projector: {folder}")
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "parameters": metric["trainable_parameters"],
                                 "checkpoint_sha256": hashes["checkpoint"],
                                 "metrics_sha256": sha(metric_path),
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"]})
    if len(rows) != 63:
        raise ValueError("V70 expected 63 matched checkpoints")
    pilot_root = root / "rebuttal_runs/LRKZ_CALIBRATED_PILOT_V69"
    replayed_pilot_cases = 0
    for system, activation in (("ieee118_acpf", "gelu"),
                               ("kuramoto64", "gelu"),
                               ("nonlinear_heat_fem", "softplus")):
        for variant in config["variants"]:
            pilot = json.loads((pilot_root / system / activation / variant / "0/metrics.json").read_text())
            current = next(row for row in rows if
                           (row["system"], row["activation"], row["variant"], row["seed"]) ==
                           (system, activation, variant, 0))
            if (abs(pilot["validation_mse"] - current["validation_mse"]) > 1e-12 or
                    abs(pilot["validation_residual"] - current["validation_residual"]) > 1e-12):
                raise ValueError(f"V70 does not reproduce V69 pilot: {system}/{activation}/{variant}")
            replayed_pilot_cases += 1
    for system, activations in config["systems"].items():
        for activation in activations:
            capacities = {row["parameters"] for row in rows
                          if row["system"] == system and row["activation"] == activation}
            if len(capacities) != 1:
                raise ValueError(f"V70 arm capacity mismatch: {system}/{activation}")
    result = {"status": "PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS",
              "models": 63, "settings": 7, "variants": config["variants"],
              "all_equal_capacity_and_budget": True,
              "pilot_cases_reproduced": replayed_pilot_cases,
              "test_or_holdout_used_for_training_or_selection": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path), "launch": sha(launch_path),
                                "code": sha(Path(__file__))}}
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
