"""Select the same inference-temperature grid for every P/R/exact-U arm."""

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


def metrics(model: CalibratedGANR, xv: torch.Tensor, yv: torch.Tensor,
            probe_x: torch.Tensor, q_probe: np.ndarray, norm: dict,
            physics, system: str) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        mse = float((model(xv) - yv).square().mean())
        prediction = model(probe_x).detach().cpu().numpy()
    physical = prediction * norm["z_scale"] + norm["z_mean"]
    if system == "ieee118_acpf":
        full = np.empty((len(q_probe), int(norm["original_output_dimension"])))
        full[:, norm["retained_output_indices"].astype(int)] = physical
        full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
        physical = full
    residual = np.mean([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(physical, q_probe)])
    return mse, float(residual)


def calibrate(workspace: Path, root: Path, config_path: Path,
              output: Path) -> dict:
    cfg = json.loads(config_path.read_text())
    full = json.loads((root / cfg["source_full_grid"]).read_text())
    old = json.loads((root / full["source_original_training_protocol"]).read_text())
    source = json.loads((root / old["source_training_data_protocol"]).read_text())
    old_settings = {(system, act) for system, acts in old["systems"].items()
                    for act in acts}
    if (cfg["protocol_id"] != "LRKZ_V116_EQUAL_ARM_VALIDATION_TEMPERATURE_CALIBRATION" or
            cfg["temperature_candidates"] != [0.25, 0.5, 1.0, 2.0, 4.0, 16.0] or
            not cfg["same_candidates_all_arms_and_seeds"] or
            cfg["test_inputs_or_labels_used_for_selection"] or
            not cfg["new_physical_test_after_calibration_freeze"] or
            output.exists()):
        raise ValueError("V116 calibration protocol invalid")
    rows = []
    torch.set_num_threads(4)
    for system in full["systems"]:
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            norm = {key: data[key] for key in data.files}
        with np.load(root / old["target_root"] / system / "targets.npz",
                     allow_pickle=False) as bank:
            projectors = bank["projectors"]
        q, z = norm["q"], norm["z"]
        x = ((q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
        y = ((z - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        val_ids = norm["val"].astype(int)
        probe_ids = val_ids[:cfg["validation_physics_count"]]
        xv = torch.as_tensor(x[val_ids], dtype=torch.float64)
        yv = torch.as_tensor(y[val_ids], dtype=torch.float64)
        probe_x = torch.as_tensor(x[probe_ids], dtype=torch.float64)
        physics = make_system(system)
        for activation in full["activations"]:
            model_root = root / full["original_model_root" if
                                     (system, activation) in old_settings else
                                     "completion_model_root"]
            for variant in full["variants"]:
                for seed in full["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    checkpoint_path = folder / "checkpoint.pt"
                    metric_path = folder / "metrics.json"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path)):
                        raise ValueError(f"V116 source checkpoint invalid: {folder}")
                    index = seed + 1 if variant == "projector_random" else 0
                    model = CalibratedGANR(q.shape[1], y.shape[1],
                                           projectors[index], activation,
                                           adapter_scale=old["stage_b"]["adapter_scale"],
                                           allocation_temperature=1.0)
                    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu",
                                                     weights_only=True)["state_dict"], strict=True)
                    model = model.double().eval()
                    candidates = []
                    for temperature in cfg["temperature_candidates"]:
                        with torch.no_grad():
                            model.log_allocation_temperature.fill_(math.log(temperature))
                        mse, residual = metrics(model, xv, yv, probe_x, q[probe_ids],
                                                norm, physics, system)
                        candidates.append({"temperature": temperature,
                                           "validation_mse": mse,
                                           "validation_residual": residual})
                    baseline = next(row for row in candidates if row["temperature"] == 1.0)
                    eligible = [row for row in candidates if row["validation_mse"] <=
                                baseline["validation_mse"] *
                                cfg["validation_mse_tolerance_vs_temperature_1"] + 1e-12]
                    selected = min(eligible, key=lambda row:
                                   (row["validation_residual"], row["temperature"]))
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "candidates": candidates,
                                 "selected_temperature": selected["temperature"],
                                 "selected_validation_mse": selected["validation_mse"],
                                 "selected_validation_residual": selected["validation_residual"],
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "metrics_sha256": sha(metric_path),
                                 "dataset_sha256": sha(dataset_path)})
                    print(f"V116 {system}/{activation}/{variant}/{seed} "
                          f"T={selected['temperature']}", flush=True)
    if len(rows) != 108:
        raise ValueError("V116 calibration incomplete")
    report = {"status": "LRKZ_V116_EQUAL_ARM_VALIDATION_TEMPERATURES_FROZEN",
              "models": 108, "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "source_grid": sha(root / cfg["source_full_grid"]),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = calibrate(args.workspace.resolve(), args.root.resolve(),
                       args.config.resolve(), args.out.resolve())
    print(json.dumps({"models": report["models"], "status": report["status"]}))


if __name__ == "__main__":
    main()
