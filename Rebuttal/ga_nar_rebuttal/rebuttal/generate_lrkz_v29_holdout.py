"""Generate new Kuramoto/Heat real-solver holdout after V28 model freeze."""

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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_V29_NEW_REAL_SOLVER_END_TO_END_CONFIRMATION" or
            config["status"] != "LOCKED_BEFORE_V28_MODEL_COMPLETION_AND_V29_LABELS" or
            config["systems"] != {"kuramoto64": ["relu", "gelu"],
                                   "nonlinear_heat_fem": ["relu", "softplus"]} or
            config["count_per_system"] != 1000 or config["solver_workers"] != 8 or
            not config["candidate_and_comparison_frozen_before_holdout_generation"] or
            config["selection_from_holdout"] or config["appendix_j_certified"] or
            config["causal_attribution_claim_allowed"]):
        raise ValueError("V29 holdout protocol changed")
    if (output / "summary.json").is_file():
        raise FileExistsError("V29 holdout already finalized")
    candidate_launch_path = root / config["candidate_source"] / "launch_summary.json"
    candidate_launch = json.loads(candidate_launch_path.read_text())
    if (candidate_launch["status"] != "LRKZ_V28_PHYSICS_ONLY_DEVELOPMENT_MATRIX_COMPLETE" or
            candidate_launch["jobs_passed"] != 12 or candidate_launch["test_evaluation_started"]):
        raise ValueError("V28 candidate models not frozen before V29 labels")
    comparison_launch_path = root / config["comparison_source"] / "launch_summary.json"
    comparison_launch = json.loads(comparison_launch_path.read_text())
    if comparison_launch["passed_processes"] != 63:
        raise ValueError("V23 comparison checkpoints incomplete")
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for system in config["systems"]:
        physical = make_system(system)
        rng = np.random.default_rng(config["sampler_seed_by_system"][system])
        count = config["count_per_system"]
        if system == "kuramoto64":
            z = rng.uniform(-.3, .3, (count, physical.state_dimension))
            q = np.asarray([physical.parameter_from_state(state) for state in z])
        else:
            q = rng.uniform(-1, 1, (count, physical.parameter_dimension))
            with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
                z = np.concatenate(list(pool.map(_generate_chunk,
                    [(system, part) for part in np.array_split(q, config["solver_workers"])])))
        residuals = np.asarray([
            np.linalg.norm(physical.residual(state, parameter)) /
            math.sqrt(physical.state_dimension)
            for state, parameter in zip(z, q)])
        if z.shape != (count, physical.state_dimension) or residuals.max() > config["physical_residual_max"]:
            raise ValueError(f"V29 physical labels invalid: {system}")
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        prior_paths = [dataset_path,
                       root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22" / system / "labels.npz",
                       root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24" / system / "labels.npz",
                       root / "rebuttal_runs/LRKZ_V27_EXTERNAL_GEOMETRY_TARGETS" / system / "targets.npz"]
        new_rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(new_rows)) != len(new_rows):
            raise ValueError("V29 contains duplicate input rows")
        overlap = {}
        for prior_path in prior_paths:
            with np.load(prior_path, allow_pickle=False) as prior:
                old_rows = {row.tobytes() for row in np.ascontiguousarray(prior["q"])}
            count_overlap = sum(row in old_rows for row in new_rows)
            if count_overlap:
                raise ValueError(f"V29 overlaps prior inputs: {prior_path}")
            overlap[str(prior_path)] = {"count": count_overlap,
                                        "sha256": sha(prior_path)}
        folder = output / system
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"V29 system output already exists: {folder}")
        folder.mkdir(parents=True)
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z, physical_residuals=residuals)
        reports.append({"system": system, "count": count,
                        "sampler_seed": config["sampler_seed_by_system"][system],
                        "max_physical_label_residual": float(residuals.max()),
                        "prior_input_overlap": overlap,
                        "labels_sha256": sha(label_path)})
        print(f"V29 labels complete: {system}", flush=True)
    report = {"status": "LRKZ_V29_NEW_REAL_SOLVER_HOLDOUT_GENERATED_UNEVALUATED",
              "systems": reports,
              "models_frozen_before_label_generation": True,
              "model_evaluation_started": False,
              "appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "candidate_launch": sha(candidate_launch_path),
                                "comparison_launch": sha(comparison_launch_path),
                                "code": sha(Path(__file__))},
              "claim_boundary": "New real-solver holdout is disjoint from original and previous external pools. V28 physics-only candidate and V23 comparator were frozen before generation; no attribution control is implied."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "systems": len(report["systems"])}, indent=2))


if __name__ == "__main__":
    main()
