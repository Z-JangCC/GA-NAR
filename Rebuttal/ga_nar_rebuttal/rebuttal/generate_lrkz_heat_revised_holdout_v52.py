"""Generate untouched real-solver Heat inputs after all V51 models freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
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
    if (config["protocol_id"] != "LRKZ_HEAT_RANK3_REVISED_GATE_REAL_SOLVER_HOLDOUT_V52" or
            config["status"] != "LOCKED_BEFORE_V51_MODEL_COMPLETION_AND_V52_LABELS" or
            config["system"] != "nonlinear_heat_fem" or
            config["count"] != 1000 or config["sampler_seed"] != 2026115291 or
            config["solver_workers"] != 8 or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["activations"] != ["relu", "gelu", "silu", "mish", "softplus", "swiglu"] or
            config["seeds"] != [0, 1, 2] or
            not config["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_six_activations_and_three_seeds_reported"] or
            not config["revised_source_numeric_gate_pass"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V52 Heat holdout protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V52 output exists: {output}")
    training_config_path = root / config["training_protocol"]
    launch_path = root / config["model_source"] / "launch_summary.json"
    verification_path = root / "audits/lrkz_heat_revised_v51_training_verification.json"
    launch, verified = (json.loads(path.read_text()) for path in
                        (launch_path, verification_path))
    if (launch["expected_jobs"] != 54 or launch["passed_processes"] != 54 or
            launch["failed_processes"] != 0 or launch["test_used_for_selection"] or
            launch["config_sha256"] != sha(training_config_path) or
            verified["status"] != "PASS_LRKZ_V51_54_ACTIVE_HEAT_RANK3_CHECKPOINTS" or
            verified["jobs"] != 54 or
            verified["source_hashes"]["launch"] != sha(launch_path)):
        raise ValueError("V52 requires all V51 models frozen and verified")
    physics = make_system(config["system"])
    rng = np.random.default_rng(config["sampler_seed"])
    q = rng.uniform(-1, 1, (config["count"], physics.parameter_dimension))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(
            _generate_chunk, [(config["system"], part)
                              for part in np.array_split(q, config["solver_workers"])])))
    wall = time.perf_counter() - started
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(z, q)])
    if (z.shape != (len(q), physics.state_dimension) or
            not np.isfinite(z).all() or not np.isfinite(residual).all() or
            residual.max() > config["physical_residual_max"]):
        raise ValueError("V52 Heat physical solver labels invalid")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" /
                    config["system"] / "dataset.npz")
    with np.load(dataset_path, allow_pickle=False) as source:
        old_rows = {row.tobytes() for row in np.ascontiguousarray(source["q"])}
    rows = [row.tobytes() for row in np.ascontiguousarray(q)]
    if len(set(rows)) != len(rows) or any(row in old_rows for row in rows):
        raise ValueError("V52 inputs overlap original supervised dataset")
    prior_paths = {
        "V22": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22/nonlinear_heat_fem/labels.npz",
        "V24": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24/nonlinear_heat_fem/labels.npz",
        "V31": root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31/nonlinear_heat_fem/labels.npz",
        "V33": root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/nonlinear_heat_fem/labels.npz",
        "V29": root / "rebuttal_runs/LRKZ_V29_REAL_SOLVER_HOLDOUT/nonlinear_heat_fem/labels.npz",
    }
    overlaps = {}
    for name, path in prior_paths.items():
        with np.load(path, allow_pickle=False) as old:
            prior = {row.tobytes() for row in np.ascontiguousarray(old["q"])}
        count = sum(row in prior for row in rows)
        if count:
            raise ValueError(f"V52 inputs overlap {name}")
        overlaps[name] = {"count": count, "source_sha256": sha(path)}
    output.mkdir(parents=True)
    labels_path = output / "labels.npz"
    np.savez_compressed(labels_path, q=q, z=z, physical_residuals=residual)
    result = {
        "status": "LRKZ_V52_NEW_HEAT_REAL_SOLVER_LABELS_UNEVALUATED",
        "count": len(q), "system": config["system"],
        "sampler_seed": config["sampler_seed"],
        "input_overlap_original": 0, "prior_holdout_overlaps": overlaps,
        "max_physical_label_residual": float(residual.max()),
        "generation_wall_sec": wall,
        "models_frozen_before_holdout_generation": True,
        "model_evaluation_started": False,
        "revised_source_numeric_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "training_config": sha(training_config_path),
            "training_launch": sha(launch_path),
            "training_verification": sha(verification_path),
            "dataset": sha(dataset_path), "labels": sha(labels_path),
            "generator_code": sha(Path(__file__)),
        },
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
