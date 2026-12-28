"""Read-only physical residual diagnostic on existing supervised validation data."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def audit(workspace: Path, root: Path, system: str,
          activation: str, output: Path) -> dict:
    config = json.loads((root / "configs/lrkz_exact_trace_training_v99.json").read_text())
    if activation not in config["systems"].get(system, ()):
        raise ValueError("unknown V99 setting")
    source = json.loads((root / config["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        val = data["val"].astype(int)
        if system == "ieee118_acpf":
            retained = data["retained_output_indices"].astype(int)
            removed = data["removed_output_indices"].astype(int)
            fixed = data["fixed_output_values"]
            full_dim = int(data["original_output_dimension"])
    with np.load(root / config["target_root"] / system / "targets.npz",
                 allow_pickle=False) as bank:
        projectors = bank["projectors"]
    x = ((q[val] - q_mean) / q_scale).astype(np.float32)
    y = ((z[val] - z_mean) / z_scale).astype(np.float32)
    physics = make_system(system)
    rows = []
    torch.set_num_threads(4)
    for variant in config["variants"]:
        for seed in config["seeds"]:
            folder = (root / "rebuttal_runs/LRKZ_EXACT_TRACE_TRAIN_V99" /
                      system / activation / variant / str(seed))
            metric = json.loads((folder / "metrics.json").read_text())
            index = seed + 1 if variant == "projector_random" else 0
            model = CalibratedGANR(q.shape[1], z.shape[1],
                                   projectors[index], activation,
                                   adapter_scale=config["stage_b"]["adapter_scale"],
                                   allocation_temperature=1.0)
            payload = torch.load(folder / "checkpoint.pt", map_location="cpu",
                                 weights_only=True)
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                predictions = [model(torch.from_numpy(x[start:start + 256]).double()).numpy()
                               for start in range(0, len(x), 256)]
            pred = np.concatenate(predictions)
            physical = pred * z_scale + z_mean
            if system == "ieee118_acpf":
                full = np.empty((len(val), full_dim))
                full[:, retained] = physical
                full[:, removed] = fixed
                physical = full
            residual = np.asarray([
                np.linalg.norm(physics.residual(state, parameter)) /
                math.sqrt(physics.state_dimension)
                for state, parameter in zip(physical, q[val])])
            rows.append({"system": system, "activation": activation,
                         "variant": variant, "seed": seed,
                         "validation_residual": float(residual.mean()),
                         "validation_mse": float(np.mean((pred - y) ** 2)),
                         "descriptor_val_pi_fit_ratio":
                             metric["descriptor_val_pi_fit_ratio"]})
    result = {"status": "LRKZ_V99_EXISTING_VALIDATION_PHYSICAL_DIAGNOSTIC",
              "system": system, "activation": activation,
              "rows": rows,
              "test_or_new_holdout_used": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--activation", required=True)
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve(),
                   args.system, args.activation, args.out.resolve())
    print(json.dumps({"status": result["status"], "rows": len(result["rows"])},
                     indent=2))


if __name__ == "__main__":
    main()
