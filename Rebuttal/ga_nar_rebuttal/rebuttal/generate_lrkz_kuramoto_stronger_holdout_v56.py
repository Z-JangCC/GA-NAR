"""Generate a new physical Kuramoto holdout after V55 freezes."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.build_lrkz_kuramoto_revised_targets_v53 import sha


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_KURAMOTO_STRONGER_ACTIVE_REAL_PHYSICS_HOLDOUT_V56" or
            config["status"] != "LOCKED_BEFORE_V55_MODEL_COMPLETION_AND_V56_LABELS" or
            config["system"] != "kuramoto64" or config["count"] != 1000 or
            config["sampler_seed"] != 2026115691 or
            config["sampler"] != "theta~U(-0.3,0.3)^63; q=parameter_from_state(theta); z=theta" or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["activations"] != ["relu", "gelu", "silu", "mish", "softplus", "swiglu"] or
            config["seeds"] != [0, 1, 2] or
            not config["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_six_activations_and_three_seeds_reported"] or
            not config["revised_source_numeric_gate_pass"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V56 Kuramoto holdout protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V56 output exists: {output}")
    training_path = root / config["training_protocol"]
    launch_path = root / config["model_source"] / "launch_summary.json"
    verification_path = root / "audits/lrkz_kuramoto_stronger_v55_training_verification.json"
    launch, verified = (json.loads(path.read_text()) for path in
                        (launch_path, verification_path))
    if (launch["expected_jobs"] != 54 or launch["passed_processes"] != 54 or
            launch["failed_processes"] != 0 or launch["test_used_for_selection"] or
            launch["config_sha256"] != sha(training_path) or
            verified["status"] != "PASS_LRKZ_V55_54_STRONGER_ACTIVE_KURAMOTO_CHECKPOINTS" or
            verified["jobs"] != 54 or
            verified["source_hashes"]["launch"] != sha(launch_path)):
        raise ValueError("V56 requires verified frozen V55 matrix")
    physics = make_system("kuramoto64")
    rng = np.random.default_rng(config["sampler_seed"])
    started = time.perf_counter()
    z = rng.uniform(-.3, .3, (1000, physics.state_dimension))
    q = np.asarray([physics.parameter_from_state(state) for state in z])
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(z, q)])
    if (q.shape != (1000, 63) or z.shape != (1000, 63) or
            not np.isfinite(q).all() or not np.isfinite(z).all() or
            residual.max() > config["physical_residual_max"]):
        raise ValueError("V56 real physics labels invalid")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" /
                    "kuramoto64/dataset.npz")
    with np.load(dataset_path, allow_pickle=False) as source:
        old_rows = {row.tobytes() for row in np.ascontiguousarray(source["q"])}
    rows = [row.tobytes() for row in np.ascontiguousarray(q)]
    if len(set(rows)) != len(rows) or any(row in old_rows for row in rows):
        raise ValueError("V56 overlaps original supervised dataset")
    prior_paths = {
        "V22": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22/kuramoto64/labels.npz",
        "V24": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24/kuramoto64/labels.npz",
        "V31": root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31/kuramoto64/labels.npz",
        "V33": root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/kuramoto64/labels.npz",
        "V29": root / "rebuttal_runs/LRKZ_V29_REAL_SOLVER_HOLDOUT/kuramoto64/labels.npz",
        "V54": root / config["prior_development_holdout"],
    }
    overlaps = {}
    for name, path in prior_paths.items():
        with np.load(path, allow_pickle=False) as old:
            prior = {row.tobytes() for row in np.ascontiguousarray(old["q"])}
        overlap = sum(row in prior for row in rows)
        if overlap:
            raise ValueError(f"V56 overlaps {name}")
        overlaps[name] = {"count": overlap, "source_sha256": sha(path)}
    output.mkdir(parents=True)
    label_path = output / "labels.npz"
    np.savez_compressed(label_path, q=q, z=z, physical_residuals=residual)
    result = {
        "status": "LRKZ_V56_NEW_KURAMOTO_REAL_PHYSICS_LABELS_UNEVALUATED",
        "count": 1000, "system": "kuramoto64", "sampler_seed": config["sampler_seed"],
        "input_overlap_original": 0, "prior_holdout_overlaps": overlaps,
        "max_physical_label_residual": float(residual.max()),
        "generation_wall_sec": time.perf_counter() - started,
        "models_frozen_before_holdout_generation": True,
        "model_evaluation_started": False,
        "revised_source_numeric_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "training_config": sha(training_path),
                          "training_launch": sha(launch_path),
                          "training_verification": sha(verification_path),
                          "dataset": sha(dataset_path), "labels": sha(label_path),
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
    print(json.dumps({"status": result["status"], "count": result["count"],
                      "max_label_residual": result["max_physical_label_residual"]}, indent=2))


if __name__ == "__main__":
    main()
