"""Generate fresh physical labels after all V63 nonphysical models freeze."""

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


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_FIVE_ARM_NO_PHYSICS_HOLDOUT_V64" or
            config["status"] != "LOCKED_BEFORE_V63_MODEL_AND_V64_LABEL_OUTCOMES" or
            config["systems"] != ["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"] or
            config["count_per_system"] != 1000 or config["solver_workers"] != 8 or
            config["sampler_seed_by_system"] != {
                "ieee118_acpf": 2026116401,
                "kuramoto64": 2026116402,
                "nonlinear_heat_fem": 2026116403,
            } or
            not config["new_models_frozen_before_label_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_seven_settings_and_three_seeds_reported"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V64 fresh holdout protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V64 label output exists: {output}")
    model_root = root / config["source_nonphysical_models"]
    launch_path = model_root / "launch_summary.json"
    verification_path = root / "audits/lrkz_nonphysical_v63_training_verification.json"
    reference_launch = root / config["source_frozen_review_controls"] / "launch_summary.json"
    launch, verification, prior_launch = (
        json.loads(path.read_text()) for path in
        (launch_path, verification_path, reference_launch))
    if (launch["expected_jobs"] != 42 or launch["passed_processes"] != 42 or
            launch["failed_processes"] != 0 or launch["test_used_for_selection"] or
            verification["status"] != "PASS_LRKZ_V63_42_NONPHYSICAL_ACTIVE_CHECKPOINTS" or
            verification["models"] != 42 or
            verification["source_hashes"]["launch"] != sha(launch_path) or
            prior_launch["passed_processes"] != 63 or prior_launch["failed_processes"] != 0):
        raise ValueError("V64 requires 42 new and 63 prior frozen checkpoints")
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
                z = np.concatenate(list(pool.map(_generate_chunk,
                    [(system, part) for part in np.array_split(q, config["solver_workers"])])))
        residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(z, q)])
        if (z.shape != (count, physics.state_dimension) or
                not np.isfinite(z).all() or not np.isfinite(residual).all() or
                residual.max() > config["physical_residual_max"]):
            raise ValueError(f"V64 solver labels invalid: {system}")
        dataset_path = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                        if system == "ieee118_acpf" else
                        workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" /
                        system / "dataset.npz")
        with np.load(dataset_path, allow_pickle=False) as source:
            source_rows = {row.tobytes() for row in np.ascontiguousarray(source["q"])}
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != count or any(row in source_rows for row in rows):
            raise ValueError(f"V64 overlaps original supervised inputs: {system}")
        previous = {
            "V22": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22" / system / "labels.npz",
            "V24": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24" / system / "labels.npz",
            "V31": root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31" / system / "labels.npz",
            "V33": root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33" / system / "labels.npz",
        }
        overlaps = {}
        for label, path in previous.items():
            with np.load(path, allow_pickle=False) as old:
                old_rows = {row.tobytes() for row in np.ascontiguousarray(old["q"])}
            overlap = sum(row in old_rows for row in rows)
            if overlap:
                raise ValueError(f"V64 overlaps {label}: {system}")
            overlaps[label] = {"count": overlap, "source_sha256": sha(path)}
        folder = output / system
        folder.mkdir(parents=True)
        labels_path = folder / "labels.npz"
        np.savez_compressed(labels_path, q=q, z=z, physical_residuals=residual)
        reports.append({"system": system, "count": count,
                        "sampler_seed": config["sampler_seed_by_system"][system],
                        "input_overlap_original": 0,
                        "prior_holdout_overlaps": overlaps,
                        "max_physical_label_residual": float(residual.max()),
                        "dataset_sha256": sha(dataset_path),
                        "labels_sha256": sha(labels_path)})
        print(f"V64 {system} labels complete", flush=True)
    result = {
        "status": "LRKZ_V64_NEW_FIVE_ARM_REAL_SOLVER_LABELS_UNEVALUATED",
        "systems": reports, "models_frozen_before_holdout_generation": True,
        "model_evaluation_started": False,
        "test_used_for_model_selection": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "new_launch": sha(launch_path),
                          "new_training_verification": sha(verification_path),
                          "prior_launch": sha(reference_launch),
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
