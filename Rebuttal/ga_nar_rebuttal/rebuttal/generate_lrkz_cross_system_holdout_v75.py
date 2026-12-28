"""Generate new solver labels after all V74 P/R/U models freeze."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_cross_system_data_v74 import load_system, sha


def generate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    audit_path = root / "audits/lrkz_cross_system_v74_training_verification.json"
    audit = json.loads(audit_path.read_text())
    if (config["protocol_id"] != "LRKZ_FOUR_SYSTEM_PHYSICAL_ORIGIN_EXTENSION_V74" or
            config["status"] != "FROZEN_BEFORE_V74_GEOMETRY_AND_MODEL_OUTCOMES" or
            audit["status"] != "PASS_LRKZ_V74_72_MATCHED_CROSS_SYSTEM_CHECKPOINTS" or
            audit["models"] != 72 or audit["source_hashes"]["config"] != sha(config_path) or
            not config["generate_holdout_after_all_models_freeze"] or
            config["test_or_holdout_used_for_selection"] or
            not config["all_systems_activations_arms_seeds_reported"]):
        raise ValueError("V75 requires the frozen complete V74 matrix")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    data_root = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_DATA_V74"
    reports = []
    for system_name in config["systems"]:
        system = load_system(root, config, system_name)
        seed = config["new_holdout_seeds"][system_name]
        q = system.sample_parameters(config["new_holdout_count_per_system"], seed=seed)
        z = system.solve_states(q)
        residual = np.asarray([
            np.linalg.norm(system.residual(state, parameter)) /
            math.sqrt(system.state_dimension)
            for state, parameter in zip(z, q)])
        if (q.shape != (config["new_holdout_count_per_system"], system.parameter_dimension) or
                z.shape != (len(q), system.state_dimension) or
                not np.isfinite(q).all() or not np.isfinite(z).all() or
                not np.isfinite(residual).all() or residual.max() > 1e-8):
            raise ValueError(f"V75 solver labels invalid: {system_name}")
        data_path = data_root / system_name / "train_val.npz"
        with np.load(data_path, allow_pickle=False) as data:
            previous = np.concatenate((data["q_train"], data["q_val"]))
        source_dataset = config["systems"][system_name]["source_dataset"]
        if source_dataset:
            with np.load(root / source_dataset, allow_pickle=False) as source:
                previous = np.concatenate((previous, source["q_test"]))
        old_rows = {row.tobytes() for row in np.ascontiguousarray(previous)}
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != len(rows) or any(row in old_rows for row in rows):
            raise ValueError(f"V75 overlaps prior inputs: {system_name}")
        folder = output / system_name
        folder.mkdir(parents=True)
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z, physical_residuals=residual)
        reports.append({"system": system_name, "count": len(q), "seed": seed,
                        "max_physical_label_residual": float(residual.max()),
                        "exact_overlap_prior_inputs": 0,
                        "labels_sha256": sha(label_path),
                        "train_val_data_sha256": sha(data_path)})
        print(f"V75 {system_name} labels generated", flush=True)
    report = {"status": "LRKZ_V75_FOUR_NEW_SYSTEM_HOLDOUTS_UNEVALUATED",
              "systems": reports, "model_count_frozen_before_labels": 72,
              "test_or_holdout_used_for_training_or_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "training_audit": sha(audit_path),
                                "generator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "systems": len(report["systems"])}, indent=2))


if __name__ == "__main__":
    main()
