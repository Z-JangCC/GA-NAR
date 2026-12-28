"""Generate fresh factorial labels only after all 84 checkpoints freeze."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.generate_lrkz_equal_search_holdout_v66 import prior_holdouts
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def generate(workspace: Path, root: Path, config_path: Path,
             output: Path) -> dict:
    config = json.loads(config_path.read_text())
    training_path = root / config["source_training_protocol"]
    training = json.loads(training_path.read_text())
    core_audit_path = root / config["source_core_training_verification"]
    ru_audit_path = root / config["source_ru_training_verification"]
    ru_config_path = root / config["source_ru_protocol"]
    core_audit = json.loads(core_audit_path.read_text())
    ru_audit = json.loads(ru_audit_path.read_text())
    source = json.loads((root / training["source_training_data_protocol"]).read_text())
    if (config["protocol_id"] != "LRKZ_H7_FOUR_ARM_FACTORIAL_FRESH_HOLDOUT_V107" or
            config["status"] != "LOCKED_BEFORE_V107_TEST_OUTCOMES" or
            config["systems"] != ["ieee118_acpf", "kuramoto64",
                                  "nonlinear_heat_fem"] or
            config["count_per_system"] != 1000 or config["model_count"] != 84 or
            config["variants"] != training["variants"] + ["random_uniform_exact"] or
            not config["test_labels_generated_after_all_checkpoints_freeze"] or
            config["test_or_holdout_used_for_model_selection"] or
            core_audit["status"] != "PASS_LRKZ_V99_63_EXACT_TRACE_MATCHED_CHECKPOINTS" or
            core_audit["models"] != 63 or
            core_audit["source_hashes"]["config"] != sha(training_path) or
            core_audit["test_or_holdout_used_for_training_or_selection"] or
            ru_audit["status"] !=
                "PASS_LRKZ_V106_21_MATCHED_RANDOM_EXACT_UNIFORM_CHECKPOINTS" or
            ru_audit["models"] != 21 or
            ru_audit["source_hashes"]["config"] != sha(ru_config_path) or
            output.exists()):
        raise ValueError("V107 requires all four factorial arms frozen")
    reports = []
    for system in config["systems"]:
        physics = make_system(system)
        count = config["count_per_system"]
        rng = np.random.default_rng(config["test_seed_by_system"][system])
        if system == "ieee118_acpf":
            scale = rng.uniform(.85, 1.15, (count, 1))
            eps = rng.uniform(-.05, .05,
                              (count, physics.parameter_dimension))
            q = scale * (1 + eps)
        elif system == "kuramoto64":
            z = rng.uniform(-.3, .3, (count, physics.state_dimension))
            q = np.asarray([physics.parameter_from_state(state) for state in z])
        else:
            q = rng.uniform(-1, 1, (count, physics.parameter_dimension))
        if system != "kuramoto64":
            with ProcessPoolExecutor(max_workers=8) as pool:
                z = np.concatenate(list(pool.map(
                    _generate_chunk, [(system, part)
                                      for part in np.array_split(q, 8)])))
        residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(z, q)])
        if (z.shape != (count, physics.state_dimension) or
                not np.isfinite(z).all() or
                not np.isfinite(residual).all() or
                residual.max() > 1e-8):
            raise ValueError(f"V107 invalid physical label: {system}")
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            old = {row.tobytes() for row in np.ascontiguousarray(data["q"])}
        prior = prior_holdouts(root, system)
        for name, folder in (("V66", "LRKZ_H7_EQUAL_SEARCH_HOLDOUT_V66"),
                             ("V71", "LRKZ_CALIBRATED_HOLDOUT_V71"),
                             ("V80", "LRKZ_TEN_SYSTEM_HOLDOUT_V80"),
                             ("V85", "LRKZ_FOUR_ACTIVATION_HOLDOUT_V85"),
                             ("V89", "LRKZ_DRS_STRESS_HOLDOUT_V89"),
                             ("V92", "LRKZ_FAIR_CONTROLS_HOLDOUT_V92"),
                             ("V100", "LRKZ_EXACT_TRACE_HOLDOUT_V100")):
            prior[name] = root / "rebuttal_runs" / folder / system / "labels.npz"
        prior_hashes = {}
        for name, path in prior.items():
            with np.load(path, allow_pickle=False) as data:
                old.update(row.tobytes() for row in np.ascontiguousarray(data["q"]))
            prior_hashes[name] = sha(path)
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != count or any(row in old for row in rows):
            raise ValueError(f"V107 overlaps prior input: {system}")
        folder = output / system
        folder.mkdir(parents=True)
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z,
                            physical_residuals=residual)
        reports.append({"system": system, "count": count,
                        "seed": config["test_seed_by_system"][system],
                        "max_physical_label_residual": float(residual.max()),
                        "exact_input_overlap": 0,
                        "prior_holdout_sha256": prior_hashes,
                        "dataset_sha256": sha(dataset_path),
                        "labels_sha256": sha(label_path)})
        print(f"V107 {system} physical labels complete", flush=True)
    report = {"status": "LRKZ_V107_FRESH_FACTORIAL_LABELS_UNEVALUATED",
              "systems": reports, "models_frozen_before_labels": 84,
              "frozen_models": core_audit["rows"] + ru_audit["rows"],
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "training_config": sha(training_path),
                                "core_training_audit": sha(core_audit_path),
                                "ru_config": sha(ru_config_path),
                                "ru_training_audit": sha(ru_audit_path),
                                "generator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "systems": len(result["systems"])}, indent=2))


if __name__ == "__main__":
    main()
