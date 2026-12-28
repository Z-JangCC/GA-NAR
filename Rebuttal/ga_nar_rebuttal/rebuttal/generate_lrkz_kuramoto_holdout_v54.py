"""Generate untouched Kuramoto solver labels after all V53 checkpoints freeze."""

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
    if (config["protocol_id"] != "LRKZ_KURAMOTO_RANK1_REVISED_GATE_REAL_SOLVER_HOLDOUT_V54" or
            config["status"] != "CORRECTED_AFTER_MODEL_FREEZE_BEFORE_VALID_V54_LABELS" or
            config["system"] != "kuramoto64" or config["count"] != 1000 or
            config["sampler_seed"] != 2026115491 or config["solver_workers"] != 0 or
            config["sampler"] != "theta~U(-0.3,0.3)^63; q=parameter_from_state(theta); z=theta" or
            config["sampler_correction_audit"] != "audits/lrkz_v54_sampler_correction.json" or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["activations"] != ["relu", "gelu", "silu", "mish", "softplus", "swiglu"] or
            config["seeds"] != [0, 1, 2] or
            not config["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_six_activations_and_three_seeds_reported"] or
            not config["revised_source_numeric_gate_pass"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V54 Kuramoto holdout protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V54 output exists: {output}")
    correction_path = root / config["sampler_correction_audit"]
    correction = json.loads(correction_path.read_text())
    if (correction["status"] != "V54_PRE_EVALUATION_SAMPLER_CORRECTION" or
            correction["invalid_attempt_bad_physical_labels"] != 1000 or
            correction["invalid_attempt_output_saved"] or
            correction["model_evaluation_started"]):
        raise ValueError("V54 sampler correction audit missing")
    training_path = root / config["training_protocol"]
    launch_path = root / config["model_source"] / "launch_summary.json"
    verification_path = root / "audits/lrkz_kuramoto_revised_v53_training_verification.json"
    launch, verified = (json.loads(path.read_text()) for path in
                        (launch_path, verification_path))
    if (launch["expected_jobs"] != 54 or launch["passed_processes"] != 54 or
            launch["failed_processes"] != 0 or launch["test_used_for_selection"] or
            launch["config_sha256"] != sha(training_path) or
            verified["status"] != "PASS_LRKZ_V53_54_ACTIVE_KURAMOTO_RANK1_CHECKPOINTS" or
            verified["jobs"] != 54 or
            verified["source_hashes"]["launch"] != sha(launch_path)):
        raise ValueError("V54 requires verified frozen V53 matrix")
    physics = make_system("kuramoto64")
    rng = np.random.default_rng(config["sampler_seed"])
    theta = rng.uniform(-.3, .3, (config["count"], physics.state_dimension))
    started = time.perf_counter()
    q = np.asarray([physics.parameter_from_state(state) for state in theta])
    z = theta
    if q.shape != (1000, 63):
        raise ValueError("V54 Kuramoto parameter dimension changed")
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(z, q)])
    if (z.shape != (len(q), physics.state_dimension) or
            not np.isfinite(z).all() or not np.isfinite(residual).all() or
            residual.max() > config["physical_residual_max"]):
        raise ValueError("V54 physical solver labels invalid")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" /
                    "kuramoto64/dataset.npz")
    with np.load(dataset_path, allow_pickle=False) as source:
        old_rows = {row.tobytes() for row in np.ascontiguousarray(source["q"])}
    rows = [row.tobytes() for row in np.ascontiguousarray(q)]
    if len(set(rows)) != len(rows) or any(row in old_rows for row in rows):
        raise ValueError("V54 inputs overlap original supervised dataset")
    prior_paths = {
        "V22": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22/kuramoto64/labels.npz",
        "V24": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24/kuramoto64/labels.npz",
        "V31": root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31/kuramoto64/labels.npz",
        "V33": root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/kuramoto64/labels.npz",
        "V29": root / "rebuttal_runs/LRKZ_V29_REAL_SOLVER_HOLDOUT/kuramoto64/labels.npz",
    }
    overlaps = {}
    for name, path in prior_paths.items():
        with np.load(path, allow_pickle=False) as old:
            prior = {row.tobytes() for row in np.ascontiguousarray(old["q"])}
        overlap = sum(row in prior for row in rows)
        if overlap:
            raise ValueError(f"V54 inputs overlap {name}")
        overlaps[name] = {"count": overlap, "source_sha256": sha(path)}
    output.mkdir(parents=True)
    labels_path = output / "labels.npz"
    np.savez_compressed(labels_path, q=q, z=z, physical_residuals=residual)
    result = {
        "status": "LRKZ_V54_NEW_KURAMOTO_REAL_SOLVER_LABELS_UNEVALUATED",
        "count": len(q), "system": "kuramoto64",
        "sampler_seed": config["sampler_seed"],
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
                          "sampler_correction_audit": sha(correction_path),
                          "dataset": sha(dataset_path), "labels": sha(labels_path),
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
