"""Verify every V65 candidate and selected frozen five-arm checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_lrkz_equal_search_v65 import source_paths


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_equal_search_v65.json"
    config = json.loads(config_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_TRAIN_V65"
    pilot_path = model_root / "pilot_launch_summary.json"
    final_path = model_root / "final_launch_summary.json"
    selection_path = model_root / "selection_summary.json"
    pilot, final, selection = (json.loads(path.read_text()) for path in
                               (pilot_path, final_path, selection_path))
    if (pilot["status"] != "LRKZ_V65_PILOT_PROCESSES_COMPLETE" or
            final["status"] != "LRKZ_V65_FINAL_PROCESSES_COMPLETE" or
            any(row["expected_jobs"] != 70 or row["passed_processes"] != 70 or
                row["failed_processes"] != 0 or row["config_sha256"] != sha(config_path) or
                row["test_or_holdout_used_for_selection"] for row in (pilot, final)) or
            final["selection_sha256"] != sha(selection_path) or
            selection["status"] != "LRKZ_V65_VALIDATION_ONLY_CANDIDATES_SELECTED" or
            selection["source_hashes"]["config"] != sha(config_path) or
            selection["source_hashes"]["pilot_launch"] != sha(pilot_path) or
            selection["arms"] != 35 or selection["candidates_per_arm"] != 2 or
            selection["test_or_holdout_used_for_selection"]):
        raise ValueError("V65 equal-budget search provenance incomplete")
    rows, chosen = [], []
    for system, activations in config["systems"].items():
        dataset_path, target_path, target_verify_path = source_paths(
            workspace, root, config, system)
        target_verified = json.loads(target_verify_path.read_text())
        if target_verified["source_hashes"]["targets"] != sha(target_path):
            raise ValueError("V65 target bank hash changed")
        with np.load(dataset_path, allow_pickle=False) as data:
            q = data["q"]
            train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        with np.load(target_path, allow_pickle=False) as bank:
            indices, centers, projectors = (bank[key] for key in
                                            ("center_indices", "centers", "projectors"))
        if (not np.isin(indices, train).all() or
                np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
                not np.array_equal(centers, q[indices])):
            raise ValueError(f"V65 target centers not train-only: {system}")
        for activation in activations:
            for variant in config["variants"]:
                key = f"{system}/{activation}/{variant}"
                selected = selection["selected_candidates"][key]
                pilot_values = {}
                for candidate in ("A", "B"):
                    folder = model_root / system / activation / variant / candidate / "0"
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    projector_index = (1 if variant in ("projector_random", "random_input_conditioning",
                                                        "random_uniform_no_physics") else 0)
                    if (metric["status"] != "LRKZ_V65_EQUAL_SEARCH_VALIDATION_ONLY_CHECKPOINT" or
                            metric["epochs_completed"] != 400 or
                            metric["source_hashes"]["config"] != sha(config_path) or
                            metric["source_hashes"]["dataset"] != sha(dataset_path) or
                            metric["source_hashes"]["targets"] != sha(target_path) or
                            metric["source_hashes"]["target_verification"] != sha(target_verify_path) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            not np.allclose(payload["state_dict"]["projector"].numpy(),
                                            projectors[projector_index], rtol=0, atol=1e-6)):
                        raise ValueError(f"V65 pilot source invalid: {folder}")
                    pilot_values[candidate] = metric["best_val_prediction_mse"]
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "candidate": candidate, "seed": 0,
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "trainable_parameters": metric["trainable_parameters"]})
                    if candidate == selected:
                        chosen.append(rows[-1])
                expected_selected = min(("A", "B"),
                                        key=lambda option: (pilot_values[option], option))
                if selected != expected_selected:
                    raise ValueError(f"V65 selection not minimum validation MSE: {key}")
                for seed in (1, 2):
                    folder = model_root / system / activation / variant / selected / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    projector_index = (seed + 1 if variant in
                                       ("projector_random", "random_input_conditioning",
                                        "random_uniform_no_physics") else 0)
                    if (metric["status"] != "LRKZ_V65_EQUAL_SEARCH_VALIDATION_ONLY_CHECKPOINT" or
                            metric["candidate"] != selected or metric["seed"] != seed or
                            metric["epochs_completed"] != 400 or
                            metric["source_hashes"]["config"] != sha(config_path) or
                            metric["source_hashes"]["dataset"] != sha(dataset_path) or
                            metric["source_hashes"]["targets"] != sha(target_path) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            not np.allclose(payload["state_dict"]["projector"].numpy(),
                                            projectors[projector_index], rtol=0, atol=1e-6)):
                        raise ValueError(f"V65 final source invalid: {folder}")
                    row = {"system": system, "activation": activation,
                           "variant": variant, "candidate": selected, "seed": seed,
                           "checkpoint_sha256": sha(checkpoint_path),
                           "trainable_parameters": metric["trainable_parameters"]}
                    rows.append(row)
                    chosen.append(row)
    if len(rows) != 140 or len(chosen) != 105:
        raise ValueError("V65 equal search or selected matrix incomplete")
    for system, activations in config["systems"].items():
        for activation in activations:
            part = [row for row in rows if row["system"] == system and
                    row["activation"] == activation]
            if len({row["trainable_parameters"] for row in part}) != 1:
                raise ValueError("V65 arm/candidate capacity differs")
    return {
        "status": "PASS_LRKZ_V65_140_EQUAL_BUDGET_SEARCH_CHECKPOINTS",
        "candidate_jobs": 70, "confirmation_jobs": 70,
        "all_trained_checkpoints": 140, "selected_models": 105,
        "settings": 7, "arms_per_setting": 5, "seeds": 3,
        "capacity_matched_within_setting": True,
        "candidate_grid_equal_for_every_arm": True,
        "all_candidates_completed_400_epochs": True,
        "test_or_holdout_used_for_selection": False,
        "selected_rows": chosen,
        "source_hashes": {"config": sha(config_path),
                          "pilot_launch": sha(pilot_path),
                          "selection": sha(selection_path),
                          "final_launch": sha(final_path),
                          "training_code": sha(root / "rebuttal/run_lrkz_equal_search_v65.py"),
                          "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"],
                      "selected_models": result["selected_models"]}, indent=2))


if __name__ == "__main__":
    main()
