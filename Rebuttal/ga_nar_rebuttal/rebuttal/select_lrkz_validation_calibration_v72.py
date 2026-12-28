"""Apply one frozen residual-aware validation calibration rule to all arms."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def select(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    train_path = root / config["source_training_protocol"]
    train = json.loads(train_path.read_text())
    source = json.loads((root / train["source_protocol"]).read_text())
    audit_path = root / config["source_training_verification"]
    audit = json.loads(audit_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_EQUAL_ARM_VALIDATION_TEMPERATURE_CALIBRATION_V72" or
            config["status"] != "FROZEN_BEFORE_V72_TEMPERATURE_SWEEP_AND_FUTURE_HOLDOUT" or
            config["candidate_absolute_temperatures"] != [.5, 1., 2., 4., 8.] or
            config["validation_mse_ceiling_ratio"] != 1.10 or
            not config["include_learned_checkpoint_temperature"] or
            not config["same_candidate_grid_and_selection_rule_for_all_63_models"] or
            config["test_or_holdout_used_for_calibration"] or
            not config["new_holdout_after_calibration_freeze"] or
            audit["status"] != "PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS" or
            audit["models"] != 63 or audit["source_hashes"]["config"] != sha(train_path)):
        raise ValueError("V72 frozen calibration inputs invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    torch.set_num_threads(4)
    model_root = root / config["source_training_root"]
    choices, candidates = [], []
    for system, activations in train["systems"].items():
        dataset_path, target_path, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
            val = data["val"].astype(int)
            x = ((q[val] - data["q_mean"]) / data["q_scale"]).astype(np.float32).astype(np.float64)
            y = ((z[val] - data["z_mean"]) / data["z_scale"]).astype(np.float32).astype(np.float64)
            z_mean, z_scale = data["z_mean"], data["z_scale"]
            if system == "ieee118_acpf":
                retained = data["retained_output_indices"].astype(int)
                removed = data["removed_output_indices"].astype(int)
                fixed = data["fixed_output_values"]
                full_dim = int(data["original_output_dimension"])
        with np.load(target_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
        physics = make_system(system)
        for activation in activations:
            for variant in train["variants"]:
                for seed in train["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric = json.loads((folder / "metrics.json").read_text())
                    checkpoint_path = folder / "checkpoint.pt"
                    if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["source_hashes"]["config"] != sha(train_path)):
                        raise ValueError(f"V72 checkpoint changed: {folder}")
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    model = CalibratedGANR(
                        q.shape[1], z.shape[1], projectors[projector_index], activation,
                        adapter_scale=train["adapter_scale"],
                        allocation_temperature=train["initial_temperature_by_system"][system])
                    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu",
                                                     weights_only=True)["state_dict"], strict=True)
                    model = model.double().eval()
                    learned_temperature = float(model.log_allocation_temperature.exp().detach())
                    options = [("learned", learned_temperature)] + [
                        (f"T{temperature:g}", temperature)
                        for temperature in config["candidate_absolute_temperatures"]]
                    key = f"{system}/{activation}/{variant}/{seed}"
                    local = []
                    for name, temperature in options:
                        with torch.no_grad():
                            model.log_allocation_temperature.fill_(math.log(temperature))
                            prediction = np.concatenate([
                                model(torch.from_numpy(x[start:start + 256]).double()).numpy()
                                for start in range(0, len(x), 256)])
                        physical = prediction * z_scale + z_mean
                        if system == "ieee118_acpf":
                            full = np.empty((len(val), full_dim))
                            full[:, retained] = physical
                            full[:, removed] = fixed
                            physical = full
                        residual = np.asarray([
                            np.linalg.norm(physics.residual(state, parameter)) /
                            math.sqrt(physics.state_dimension)
                            for state, parameter in zip(physical, q[val])])
                        row = {"key": key, "candidate": name, "temperature": temperature,
                               "validation_mse": float(np.mean((prediction - y) ** 2)),
                               "validation_residual": float(residual.mean())}
                        local.append(row)
                        candidates.append(row)
                    baseline = local[0]
                    if (abs(baseline["validation_mse"] - metric["validation_mse"]) > 5e-8 or
                            abs(baseline["validation_residual"] - metric["validation_residual"]) > 5e-8):
                        raise ValueError(f"V72 original checkpoint replay mismatch: {folder}")
                    ceiling = baseline["validation_mse"] * config["validation_mse_ceiling_ratio"]
                    allowed = [row for row in local if row["validation_mse"] <= ceiling + 1e-12]
                    if not allowed:
                        raise ValueError(f"V72 no admissible calibration: {folder}")
                    chosen = min(allowed, key=lambda row: (
                        row["validation_residual"], row["candidate"] != "learned",
                        row["temperature"]))
                    choices.append({"key": key, "selected_candidate": chosen["candidate"],
                                    "selected_temperature": chosen["temperature"],
                                    "selected_validation_mse": chosen["validation_mse"],
                                    "selected_validation_residual": chosen["validation_residual"],
                                    "baseline_validation_mse": baseline["validation_mse"],
                                    "baseline_validation_residual": baseline["validation_residual"],
                                    "mse_ceiling": ceiling,
                                    "checkpoint_sha256": sha(checkpoint_path)})
                    print(f"V72 selected {key}: {chosen['candidate']}", flush=True)
    if len(choices) != 63 or len(candidates) != 378:
        raise ValueError("V72 incomplete common calibration sweep")
    report = {"status": "LRKZ_V72_63_EQUAL_ARM_VALIDATION_CALIBRATIONS_FROZEN",
              "models": 63, "candidates": 378, "choices": choices,
              "all_candidates": candidates,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "training_config": sha(train_path),
                                "training_audit": sha(audit_path),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = select(args.workspace.resolve(), args.root.resolve(),
                    args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
