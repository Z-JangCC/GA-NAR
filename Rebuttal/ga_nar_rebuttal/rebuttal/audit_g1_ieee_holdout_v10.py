"""Validate the independent IEEE solver holdout without evaluating a model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.generate_g1_ieee_holdout_v10 import sha


def row_hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in rows}


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/g1_ieee_independent_holdout_v10.json"
    config = json.loads(config_path.read_text())
    folder = root / config["output"]
    summary_path, labels_path = folder / "summary.json", folder / "labels.npz"
    summary = json.loads(summary_path.read_text())
    dataset_path = root / config["source_dataset"]
    if (summary["status"] != "G1_IEEE_V10_REAL_SOLVER_HOLDOUT_GENERATED_NOT_EVALUATED" or
            summary["count"] != 2000 or summary["sampler_seed"] != config["sampler_seed"] or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["labels"] != sha(labels_path) or
            summary["source_hashes"]["code"] != sha(root / "rebuttal/generate_g1_ieee_holdout_v10.py") or
            summary["test_used_for_training_or_hyperparameters"] or
            summary["model_evaluation_started"]):
        raise ValueError("V10 holdout source or config changed")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        existing_q = dataset["q"]
        splits = {name: dataset[name].astype(int) for name in ("train", "val", "test")}
        removed = dataset["removed_output_indices"].astype(int)
        fixed = dataset["fixed_output_values"]
    if (q.shape != (2000, 99) or z.shape != (2000, 181) or
            not np.isfinite(q).all() or not np.isfinite(z).all() or
            not np.allclose(z[:, removed], fixed, rtol=0, atol=1e-10)):
        raise ValueError("V10 holdout violates IEEE physical data protocol")
    unique = row_hashes(q)
    overlaps = {name: len(unique & row_hashes(existing_q[indices]))
                for name, indices in splits.items()}
    pool_hashes = {}
    for index, relative in enumerate(config["other_label_pools"]):
        pool_path = root / relative
        with np.load(pool_path, allow_pickle=False) as pool:
            pool_q = pool["q"]
        overlaps[f"existing_extra_pool_{index}"] = len(unique & row_hashes(pool_q))
        pool_hashes[str(index)] = sha(pool_path)
    if len(unique) != len(q) or any(overlaps.values()):
        raise ValueError("V10 holdout overlaps source data or extra-label pool")
    system = make_system("ieee118_acpf")
    physical_residual = np.asarray([
        np.linalg.norm(system.residual(state, parameter)) /
        math.sqrt(system.state_dimension)
        for parameter, state in zip(q, z)])
    if not np.isfinite(physical_residual).all() or physical_residual.max() > config["physical_residual_max"]:
        raise ValueError("V10 holdout contains failed physical solver labels")
    report = {"status": "PASS_G1_IEEE_V10_INDEPENDENT_REAL_SOLVER_HOLDOUT_NOT_EVALUATED",
              "count": len(q), "unique_inputs": len(unique),
              "exact_input_overlaps": overlaps,
              "max_physical_label_residual": float(physical_residual.max()),
              "median_physical_label_residual": float(np.median(physical_residual)),
              "test_used_for_training_or_hyperparameters": False,
              "model_evaluation_started": False,
              "source_hashes": {"config": sha(config_path),
                                "summary": sha(summary_path),
                                "labels": sha(labels_path),
                                "original_dataset": sha(dataset_path),
                                "other_label_pools": pool_hashes,
                                "code": sha(Path(__file__))},
              "scope": "A new physical IEEE holdout is split-disjoint and solver-validated before revised-method selection. Only label quality and overlap are examined; model MSE and residual remain unobserved."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({"status": report["status"],
                      "max_physical_label_residual": report["max_physical_label_residual"],
                      "exact_input_overlaps": report["exact_input_overlaps"]}, indent=2))


if __name__ == "__main__":
    main()
