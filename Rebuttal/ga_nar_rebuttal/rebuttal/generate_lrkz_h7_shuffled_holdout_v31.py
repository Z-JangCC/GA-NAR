"""Generate new real-solver holdout after V30 shuffled controls freeze."""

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
    if (config["protocol_id"] != "LRKZ_H7_SHUFFLED_TARGET_EXTERNAL_HOLDOUT_V31" or
            config["status"] != "LOCKED_BEFORE_V30_MODEL_COMPLETION_AND_V31_LABELS" or
            config["systems"] != ["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"] or
            config["count_per_system"] != 1000 or config["solver_workers"] != 8 or
            config["variants_to_evaluate"] != ["physics_true", "projector_random",
                                                "allocation_uniform", "targets_shuffled"] or
            not config["models_frozen_before_holdout_generation"] or
            config["test_used_for_selection"] or config["appendix_j_certified"]):
        raise ValueError("V31 holdout protocol changed")
    if (output / "summary.json").is_file():
        raise FileExistsError("V31 holdout already finalized")
    candidate_launch_path = root / config["candidate_source"] / "launch_summary.json"
    reference_launch_path = root / config["reference_source"] / "launch_summary.json"
    candidate = json.loads(candidate_launch_path.read_text())
    reference = json.loads(reference_launch_path.read_text())
    if (candidate["status"] != "LRKZ_H7_V30_SHUFFLED_MATRIX_PROCESSES_COMPLETE" or
            candidate["passed_processes"] != 21 or reference["passed_processes"] != 63):
        raise ValueError("V30/V23 checkpoints not frozen before V31 labels")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for system in config["systems"]:
        physical = make_system(system)
        rng = np.random.default_rng(config["sampler_seed_by_system"][system])
        count = config["count_per_system"]
        if system == "ieee118_acpf":
            scale = rng.uniform(.85, 1.15, (count, 1))
            epsilon = rng.uniform(-.05, .05, (count, physical.parameter_dimension))
            q = scale * (1 + epsilon)
        elif system == "kuramoto64":
            z = rng.uniform(-.3, .3, (count, physical.state_dimension))
            q = np.asarray([physical.parameter_from_state(state) for state in z])
        else:
            q = rng.uniform(-1, 1, (count, physical.parameter_dimension))
        if system != "kuramoto64":
            with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
                z = np.concatenate(list(pool.map(_generate_chunk,
                    [(system, part) for part in np.array_split(q, config["solver_workers"])])))
        residuals = np.asarray([
            np.linalg.norm(physical.residual(state, parameter)) /
            math.sqrt(physical.state_dimension)
            for state, parameter in zip(z, q)])
        if (z.shape != (count, physical.state_dimension) or
                not np.isfinite(z).all() or residuals.max() > config["physical_residual_max"]):
            raise ValueError(f"V31 physical labels invalid: {system}")
        dataset_path = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                        if system == "ieee118_acpf" else
                        workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz")
        prior_paths = [dataset_path,
                       root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22" / system / "labels.npz",
                       root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24" / system / "labels.npz"]
        if system == "ieee118_acpf":
            prior_paths.append(root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz")
        else:
            prior_paths.extend((root / "rebuttal_runs/LRKZ_V27_EXTERNAL_GEOMETRY_TARGETS" / system / "targets.npz",
                                root / "rebuttal_runs/LRKZ_V29_REAL_SOLVER_HOLDOUT" / system / "labels.npz"))
        new_rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(new_rows)) != len(new_rows):
            raise ValueError("V31 has duplicate input rows")
        prior_overlap = {}
        for path in prior_paths:
            with np.load(path, allow_pickle=False) as prior:
                old_rows = {row.tobytes() for row in np.ascontiguousarray(prior["q"])}
            overlap = sum(row in old_rows for row in new_rows)
            if overlap:
                raise ValueError(f"V31 overlaps previous input pool: {path}")
            prior_overlap[str(path)] = {"count": overlap, "sha256": sha(path)}
        folder = output / system
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"V31 system output exists: {folder}")
        folder.mkdir(parents=True)
        path = folder / "labels.npz"
        np.savez_compressed(path, q=q, z=z, physical_residuals=residuals)
        records.append({"system": system, "count": count,
                        "sampler_seed": config["sampler_seed_by_system"][system],
                        "max_physical_label_residual": float(residuals.max()),
                        "prior_overlap": prior_overlap,
                        "labels_sha256": sha(path)})
        print(f"V31 labels complete: {system}", flush=True)
    report = {"status": "LRKZ_V31_NEW_PHYSICAL_HOLDOUT_GENERATED_UNEVALUATED",
              "systems": records,
              "models_frozen_before_label_generation": True,
              "model_evaluation_started": False,
              "appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "candidate_launch": sha(candidate_launch_path),
                                "reference_launch": sha(reference_launch_path),
                                "generator_code": sha(Path(__file__))},
              "claim_boundary": "V31 inputs are new real-solver samples with zero exact overlap against original and previous external pools. No V31 outcomes select any V23/V30 model."}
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
