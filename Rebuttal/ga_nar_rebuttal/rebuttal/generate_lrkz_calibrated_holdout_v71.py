"""Generate fresh physical labels only after all 63 V70 models freeze."""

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


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_CALIBRATED_THREE_ARM_FRESH_HOLDOUT_V71" or
            config["status"] != "LOCKED_BEFORE_V70_MODEL_AND_V71_LABEL_OUTCOMES" or
            config["systems"] != ["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"] or
            config["sampler_seed_by_system"] != {
                "ieee118_acpf": 2026117101, "kuramoto64": 2026117102,
                "nonlinear_heat_fem": 2026117103} or
            config["count_per_system"] != 1000 or config["solver_workers"] != 8 or
            not config["new_holdout_after_all_models_freeze"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_7_settings_3_arms_3_seeds_reported"] or
            config["original_appendix_j_certified"] or
            config["submitted_architecture_unchanged"]):
        raise ValueError("V71 locked holdout protocol invalid")
    if (output / "summary.json").exists():
        raise FileExistsError(output / "summary.json")
    train_path = root / config["training_protocol"]
    train = json.loads(train_path.read_text())
    source = json.loads((root / train["source_protocol"]).read_text())
    audit_path = root / config["training_verification"]
    audit = json.loads(audit_path.read_text())
    if (audit["status"] != "PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS" or
            audit["models"] != 63 or audit["source_hashes"]["config"] != sha(train_path) or
            audit["test_or_holdout_used_for_training_or_selection"]):
        raise ValueError("V71 requires frozen and audited V70 model matrix")
    reports = []
    for system in config["systems"]:
        physics = make_system(system)
        count = config["count_per_system"]
        rng = np.random.default_rng(config["sampler_seed_by_system"][system])
        if system == "ieee118_acpf":
            scale = rng.uniform(.85, 1.15, (count, 1))
            eps = rng.uniform(-.05, .05, (count, physics.parameter_dimension))
            q = scale * (1 + eps)
        elif system == "kuramoto64":
            states = rng.uniform(-.3, .3, (count, physics.state_dimension))
            q = np.asarray([physics.parameter_from_state(state) for state in states])
        else:
            q = rng.uniform(-1, 1, (count, physics.parameter_dimension))
        folder = output / system
        label_path = folder / "labels.npz"
        if label_path.is_file():
            with np.load(label_path, allow_pickle=False) as saved:
                saved_q, z, saved_residual = (saved[key] for key in
                                              ("q", "z", "physical_residuals"))
            if not np.array_equal(saved_q, q):
                raise ValueError(f"V71 existing labels do not match locked sampler: {system}")
        elif system == "kuramoto64":
            z = states
        else:
            with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
                z = np.concatenate(list(pool.map(
                    _generate_chunk, [(system, chunk)
                                      for chunk in np.array_split(q, config["solver_workers"])])))
        residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(z, q)])
        if (z.shape != (count, physics.state_dimension) or
                not np.isfinite(z).all() or not np.isfinite(residual).all() or
                residual.max() > config["physical_residual_max"]):
            raise ValueError(f"V71 solver label invalid: {system}")
        if label_path.is_file() and not np.allclose(
                saved_residual, residual, rtol=0, atol=1e-12):
            raise ValueError(f"V71 existing residual vectors differ: {system}")
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as dataset:
            source_rows = {row.tobytes() for row in np.ascontiguousarray(dataset["q"])}
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != count or any(row in source_rows for row in rows):
            raise ValueError(f"V71 overlaps original supervised inputs: {system}")
        predecessors = prior_holdouts(root, system)
        predecessors["V66"] = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_HOLDOUT_V66" / system / "labels.npz"
        overlap = {}
        for name, path in predecessors.items():
            with np.load(path, allow_pickle=False) as old:
                old_rows = {row.tobytes() for row in np.ascontiguousarray(old["q"])}
            count_overlap = sum(row in old_rows for row in rows)
            if count_overlap:
                raise ValueError(f"V71 overlaps prior {name}: {system}")
            overlap[name] = {"count": 0, "sha256": sha(path)}
        if not label_path.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(label_path, q=q, z=z, physical_residuals=residual)
        reports.append({"system": system, "count": count,
                        "sampler_seed": config["sampler_seed_by_system"][system],
                        "input_overlap_original": 0, "prior_holdout_overlaps": overlap,
                        "max_physical_label_residual": float(residual.max()),
                        "dataset_sha256": sha(dataset_path),
                        "labels_sha256": sha(label_path)})
        print(f"V71 {system} physical labels complete", flush=True)
    report = {"status": "LRKZ_V71_FRESH_REAL_SOLVER_LABELS_UNEVALUATED",
              "systems": reports, "models_frozen_before_holdout_generation": True,
              "model_evaluation_started": False,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "training_config": sha(train_path),
                                "training_audit": sha(audit_path),
                                "generator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "systems": len(report["systems"])}, indent=2))


if __name__ == "__main__":
    main()
