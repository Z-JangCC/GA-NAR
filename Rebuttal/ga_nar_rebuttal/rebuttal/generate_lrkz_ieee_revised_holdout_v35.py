"""Generate a fresh IEEE physical holdout after V34 model freeze."""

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


def generate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_REVISED_GATE_REAL_SOLVER_HOLDOUT_V35" or
            config["status"] != "LOCKED_BEFORE_V35_LABEL_GENERATION" or
            config["system"] != "ieee118_acpf" or config["count"] != 1000 or
            config["sampler_seed"] != 2026113591 or config["solver_workers"] != 8 or
            not config["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_six_activations_and_three_seeds_reported"] or
            config["original_appendix_j_certified"] or config["paper_faithful_submitted_claim"]):
        raise ValueError("V35 holdout protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V35 output exists: {output}")
    model_root = root / config["model_source"]
    launch_path = model_root / "launch_summary.json"
    training_verification_path = root / "audits/lrkz_ieee_revised_v34_training_verification.json"
    launch = json.loads(launch_path.read_text())
    verified = json.loads(training_verification_path.read_text())
    if (launch["expected_jobs"] != 54 or launch["passed_processes"] != 54 or
            launch["failed_processes"] != 0 or launch["test_used_for_selection"] or
            launch["config_sha256"] != sha(root / config["training_protocol"]) or
            verified["status"] != "PASS_LRKZ_V34_54_ACTIVE_REVISED_GATE_IEEE_CHECKPOINTS" or
            verified["jobs"] != 54 or verified["source_hashes"]["launch"] != sha(launch_path)):
        raise ValueError("V34 models are not all frozen and verified")
    physics = make_system("ieee118_acpf")
    rng = np.random.default_rng(config["sampler_seed"])
    scale = rng.uniform(.85, 1.15, (config["count"], 1))
    eps = rng.uniform(-.05, .05, (config["count"], physics.parameter_dimension))
    q = scale * (1 + eps)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
            [("ieee118_acpf", part) for part in np.array_split(q, config["solver_workers"])])))
    generation_wall_sec = time.perf_counter() - started
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(z, q)])
    if (z.shape != (config["count"], physics.state_dimension) or
            not np.isfinite(z).all() or not np.isfinite(residual).all() or
            residual.max() > config["physical_residual_max"]):
        raise ValueError("V35 real-solver labels invalid")
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as source:
        original_rows = {row.tobytes() for row in np.ascontiguousarray(source["q"])}
    new_rows = [row.tobytes() for row in np.ascontiguousarray(q)]
    if len(set(new_rows)) != len(new_rows) or any(row in original_rows for row in new_rows):
        raise ValueError("V35 overlaps original supervised inputs")
    priors = {
        "V22": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22/ieee118_acpf/labels.npz",
        "V24": root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24/ieee118_acpf/labels.npz",
        "V31": root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31/ieee118_acpf/labels.npz",
        "V33": root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/ieee118_acpf/labels.npz",
    }
    overlaps = {}
    for label, path in priors.items():
        with np.load(path, allow_pickle=False) as previous:
            previous_rows = {row.tobytes() for row in np.ascontiguousarray(previous["q"])}
        count = sum(row in previous_rows for row in new_rows)
        if count:
            raise ValueError(f"V35 overlaps {label}")
        overlaps[label] = {"count": count, "source_sha256": sha(path)}
    output.mkdir(parents=True, exist_ok=True)
    labels_path = output / "labels.npz"
    np.savez_compressed(labels_path, q=q, z=z, physical_residuals=residual)
    result = {
        "status": "LRKZ_V35_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED",
        "count": len(q), "system": "ieee118_acpf",
        "sampler_seed": config["sampler_seed"],
        "input_overlap_original": 0, "prior_holdout_overlaps": overlaps,
        "max_physical_label_residual": float(residual.max()),
        "generation_wall_sec": generation_wall_sec,
        "models_frozen_before_holdout_generation": True,
        "model_evaluation_started": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "training_launch": sha(launch_path),
                          "training_verification": sha(training_verification_path),
                          "dataset": sha(dataset_path), "labels": sha(labels_path),
                          "generator_code": sha(Path(__file__))},
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "count": result["count"],
                      "max_residual": result["max_physical_label_residual"]}, indent=2))


if __name__ == "__main__":
    main()
