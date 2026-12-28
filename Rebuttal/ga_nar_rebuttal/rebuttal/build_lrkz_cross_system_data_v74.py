"""Build train/validation-only data for four LrKz extension systems."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_system(root: Path, config: dict, name: str):
    spec = config["systems"][name]
    if name == "nonlinear_resistor_4x4":
        from rebuttal.systems.nonlinear_resistor import NonlinearResistorNetwork
        return NonlinearResistorNetwork()
    source = Path(config["source_root"]) / "src"
    if not source.is_dir():
        raise FileNotFoundError(source)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from implicit_surrogate.systems.field_equilibria import (
        AllenCahn2DEquilibriumSystem, CoupledDuffingEquilibriumSystem,
        ShallowWater2DFreeSurfaceSystem,
    )
    classes = {"coupled_duffing": CoupledDuffingEquilibriumSystem,
               "allen_cahn_2d": AllenCahn2DEquilibriumSystem,
               "shallow_water_2d": ShallowWater2DFreeSurfaceSystem}
    model = classes[name](side=spec["side"])
    if model.benchmark_id != name:
        raise ValueError(f"source system identity mismatch: {name}")
    return model


def build(root: Path, config_path: Path, output: Path, system_name: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_FOUR_SYSTEM_PHYSICAL_ORIGIN_EXTENSION_V74" or
            config["status"] != "FROZEN_BEFORE_V74_GEOMETRY_AND_MODEL_OUTCOMES" or
            system_name not in config["systems"] or
            not config["train_only_geometry"] or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("V74 data protocol invalid")
    folder = output / system_name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    system = load_system(root, config, system_name)
    spec = config["systems"][system_name]
    source_path = root / spec["source_dataset"] if spec["source_dataset"] else None
    if source_path is None:
        q_train = system.sample_parameters(config["train_count"], seed=spec["train_seed"])
        q_val = system.sample_parameters(config["validation_count"], seed=spec["validation_seed"])
        z_train = system.solve_states(q_train)
        z_val = system.solve_states(q_val)
    else:
        with np.load(source_path, allow_pickle=False) as source:
            q_train, z_train = source["q_train"], source["z_train"]
            q_val, z_val = source["q_val"], source["z_val"]
    if (q_train.shape != (config["train_count"], system.parameter_dimension) or
            q_val.shape != (config["validation_count"], system.parameter_dimension) or
            z_train.shape != (config["train_count"], system.state_dimension) or
            z_val.shape != (config["validation_count"], system.state_dimension) or
            not all(np.isfinite(array).all() for array in (q_train, q_val, z_train, z_val))):
        raise ValueError(f"V74 data invalid: {system_name}")
    q_train_rows = {row.tobytes() for row in np.ascontiguousarray(q_train)}
    q_val_rows = {row.tobytes() for row in np.ascontiguousarray(q_val)}
    if (len(q_train_rows) != len(q_train) or len(q_val_rows) != len(q_val) or
            q_train_rows.intersection(q_val_rows)):
        raise ValueError(f"V74 train/validation input overlap: {system_name}")
    train_residual = max(float(np.max(np.abs(system.residual(z, q))))
                         for z, q in zip(z_train, q_train))
    val_residual = max(float(np.max(np.abs(system.residual(z, q))))
                       for z, q in zip(z_val, q_val))
    if max(train_residual, val_residual) > 1e-8:
        raise ValueError(f"V74 solver labels fail physical residual: {system_name}")
    q_mean, q_scale = q_train.mean(0), np.maximum(q_train.std(0), 1e-8)
    z_mean, z_scale = z_train.mean(0), np.maximum(z_train.std(0), 1e-8)
    folder.mkdir(parents=True)
    path = folder / "train_val.npz"
    np.savez_compressed(path, q_train=q_train, z_train=z_train,
                        q_val=q_val, z_val=z_val, q_mean=q_mean, q_scale=q_scale,
                        z_mean=z_mean, z_scale=z_scale)
    report = {"status": "LRKZ_V74_TRAIN_VALIDATION_ONLY_DATA",
              "system": system_name, "train_count": len(q_train),
              "validation_count": len(q_val),
              "parameter_dimension": system.parameter_dimension,
              "state_dimension": system.state_dimension,
              "train_val_exact_input_overlap": 0,
              "train_max_abs_solver_residual": train_residual,
              "validation_max_abs_solver_residual": val_residual,
              "test_labels_created_or_used": False,
              "source_hashes": {"config": sha(config_path),
                                "source_dataset": sha(source_path) if source_path else None,
                                "source_system_code": sha(
                                    root / "rebuttal/systems/nonlinear_resistor.py"
                                    if system_name == "nonlinear_resistor_4x4" else
                                    Path(config["source_root"]) /
                                    "src/implicit_surrogate/systems/field_equilibria.py"),
                                "data": sha(path), "builder": sha(Path(__file__))}}
    (folder / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--system", required=True)
    args = parser.parse_args()
    report = build(args.root.resolve(), args.config.resolve(),
                   args.out.resolve(), args.system)
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "train_count", "validation_count",
                       "parameter_dimension", "state_dimension")}, indent=2))


if __name__ == "__main__":
    main()
