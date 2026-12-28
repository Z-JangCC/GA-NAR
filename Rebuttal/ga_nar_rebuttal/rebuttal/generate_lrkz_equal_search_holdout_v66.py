"""Generate V66 physical labels only after V65 equal-search models freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prior_holdouts(root: Path, system: str) -> dict[str, Path]:
    paths = {
        "V22": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22" / system / "labels.npz",
        "V24": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24" / system / "labels.npz",
        "V31": root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31" / system / "labels.npz",
        "V33": root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33" / system / "labels.npz",
        "V64": root / "rebuttal_runs/LRKZ_H7_NONPHYSICAL_HOLDOUT_V64" / system / "labels.npz",
    }
    paths.update({
        "ieee118_acpf": {
            "V35": root / "rebuttal_runs/LRKZ_IEEE_REVISED_HOLDOUT_V35/labels.npz",
            "V37": root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_V37/labels.npz",
            "V58": root / "rebuttal_runs/LRKZ_IEEE_STRONGER_HOLDOUT_V58/labels.npz",
        },
        "kuramoto64": {
            "V54": root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_HOLDOUT_V54/labels.npz",
            "V56": root / "rebuttal_runs/LRKZ_KURAMOTO_STRONGER_HOLDOUT_V56/labels.npz",
            "V60": root / "rebuttal_runs/LRKZ_KURAMOTO_FIXED_EPOCH_HOLDOUT_V60/labels.npz",
        },
        "nonlinear_heat_fem": {
            "V52": root / "rebuttal_runs/LRKZ_HEAT_REVISED_HOLDOUT_V52/labels.npz",
        },
    }[system])
    return paths


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_EQUAL_SEARCH_FIVE_ARM_FRESH_HOLDOUT_V66" or
            config["status"] != "LOCKED_BEFORE_V65_MODEL_AND_V66_LABEL_OUTCOMES" or
            config["systems"] != ["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"] or
            config["sampler_seed_by_system"] != {
                "ieee118_acpf": 2026116601, "kuramoto64": 2026116602,
                "nonlinear_heat_fem": 2026116603,
            } or config["count_per_system"] != 1000 or
            config["solver_workers"] != 8 or
            not config["new_holdout_after_all_models_freeze"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_7_settings_5_arms_3_seeds_reported"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V66 prelocked holdout protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V66 labels already exist: {output}")
    training_config_path = root / config["training_protocol"]
    selection_path = root / config["selection_report"]
    training_audit_path = root / config["training_verification"]
    selection, training_audit = (json.loads(path.read_text()) for path in
                                 (selection_path, training_audit_path))
    if (selection["status"] != "LRKZ_V65_VALIDATION_ONLY_CANDIDATES_SELECTED" or
            selection["arms"] != 35 or
            selection["source_hashes"]["config"] != sha(training_config_path) or
            selection["test_or_holdout_used_for_selection"] or
            training_audit["status"] != "PASS_LRKZ_V65_140_EQUAL_BUDGET_SEARCH_CHECKPOINTS" or
            training_audit["selected_models"] != 105 or
            training_audit["source_hashes"]["selection"] != sha(selection_path) or
            training_audit["source_hashes"]["config"] != sha(training_config_path) or
            training_audit["test_or_holdout_used_for_selection"]):
        raise ValueError("V66 requires all V65 models frozen and audited")
    training = json.loads(training_config_path.read_text())
    reports = []
    for system in config["systems"]:
        physics = make_system(system)
        rng = np.random.default_rng(config["sampler_seed_by_system"][system])
        count = config["count_per_system"]
        if system == "ieee118_acpf":
            scale = rng.uniform(.85, 1.15, (count, 1))
            eps = rng.uniform(-.05, .05, (count, physics.parameter_dimension))
            q = scale * (1 + eps)
        elif system == "kuramoto64":
            z = rng.uniform(-.3, .3, (count, physics.state_dimension))
            q = np.asarray([physics.parameter_from_state(state) for state in z])
        else:
            q = rng.uniform(-1, 1, (count, physics.parameter_dimension))
        if system != "kuramoto64":
            with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
                z = np.concatenate(list(pool.map(
                    _generate_chunk, [(system, part)
                                      for part in np.array_split(q, config["solver_workers"])])))
        residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(z, q)])
        if (z.shape != (count, physics.state_dimension) or
                not np.isfinite(z).all() or not np.isfinite(residual).all() or
                residual.max() > config["physical_residual_max"]):
            raise ValueError(f"V66 physical labels invalid: {system}")
        dataset_path = (root / training["ieee_dataset"] if system == "ieee118_acpf" else
                        workspace / training["source_release"] / "data_store/processed" /
                        system / "dataset.npz")
        with np.load(dataset_path, allow_pickle=False) as source:
            source_rows = {row.tobytes() for row in np.ascontiguousarray(source["q"])}
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != count or any(row in source_rows for row in rows):
            raise ValueError(f"V66 overlaps supervised inputs: {system}")
        overlaps = {}
        for name, path in prior_holdouts(root, system).items():
            with np.load(path, allow_pickle=False) as previous:
                prior_rows = {row.tobytes() for row in np.ascontiguousarray(previous["q"])}
            overlap = sum(row in prior_rows for row in rows)
            if overlap:
                raise ValueError(f"V66 overlaps prior {name}: {system}")
            overlaps[name] = {"count": 0, "source_sha256": sha(path)}
        folder = output / system
        folder.mkdir(parents=True)
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z,
                            physical_residuals=residual)
        reports.append({"system": system, "count": count,
                        "sampler_seed": config["sampler_seed_by_system"][system],
                        "input_overlap_original": 0,
                        "prior_holdout_overlaps": overlaps,
                        "max_physical_label_residual": float(residual.max()),
                        "dataset_sha256": sha(dataset_path),
                        "labels_sha256": sha(label_path)})
        print(f"V66 {system} labels complete", flush=True)
    result = {
        "status": "LRKZ_V66_FRESH_REAL_SOLVER_LABELS_UNEVALUATED",
        "systems": reports,
        "models_frozen_before_holdout_generation": True,
        "model_evaluation_started": False,
        "test_or_holdout_used_for_selection": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "training_config": sha(training_config_path),
                          "selection": sha(selection_path),
                          "training_audit": sha(training_audit_path),
                          "generator_code": sha(Path(__file__))},
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "systems": len(result["systems"])},
                     indent=2))


if __name__ == "__main__":
    main()
