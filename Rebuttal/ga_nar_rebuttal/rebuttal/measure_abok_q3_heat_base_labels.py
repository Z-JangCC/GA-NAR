"""Measure a fresh Heat training-size solver-label generation run."""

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
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in rows}


def measure(workspace: Path, config_path: Path) -> dict:
    workspace, config_path = workspace.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_HEAT_BASE_LABEL_COST_V1" or
            config["label_count"] != 10000 or config["solver_workers"] != 16 or
            config["continuation_calls_per_label"] != 4 or
            config["model_training_allowed"] or config["test_used_for_selection"]):
        raise ValueError("Heat base-label timing protocol changed")
    dataset_path = workspace / config["source_dataset"]
    prior_path = workspace / config["prior_extra_labels"]
    out = workspace / config["output"]
    labels_path = out / "labels.npz"
    if labels_path.exists():
        raise FileExistsError("Heat base-label cost run already exists; audit instead")
    system = make_system("nonlinear_heat_fem")
    rng = np.random.default_rng(config["sampler_seed"])
    q = rng.uniform(-1, 1, (config["label_count"], system.parameter_dimension))
    with np.load(dataset_path, allow_pickle=False) as original:
        existing_q = original["q"]
        splits = {name: original[name].astype(int) for name in ("train", "val", "test")}
    with np.load(prior_path, allow_pickle=False) as prior:
        prior_q = prior["q"]
    unique = row_hashes(q)
    overlaps = {name: len(unique & row_hashes(existing_q[index]))
                for name, index in splits.items()}
    overlaps["prior_extra_labels"] = len(unique & row_hashes(prior_q))
    if len(unique) != len(q) or any(overlaps.values()):
        raise ValueError("fresh Heat cost labels overlap a protected split or pool")
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(
            _generate_chunk,
            [("nonlinear_heat_fem", part) for part in np.array_split(q, config["solver_workers"])])))
    wall = time.perf_counter() - started
    if z.shape != (len(q), system.state_dimension) or not np.isfinite(z).all():
        raise ValueError("Heat base-label generation incomplete")
    residual = np.asarray([
        np.linalg.norm(system.residual(zz, qq)) / math.sqrt(system.state_dimension)
        for qq, zz in zip(q, z)])
    if not np.isfinite(residual).all() or residual.max() > 1e-8:
        raise ValueError("Heat base-label pool contains failed solver outputs")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(labels_path, q=q, z=z)
    report = {
        "status": "PASS_FRESH_HEAT_TRAIN_SIZE_LABEL_COST",
        "count": len(q), "workers": config["solver_workers"],
        "wall_sec": wall,
        "nominal_continuation_calls": len(q) * config["continuation_calls_per_label"],
        "max_physical_residual": float(residual.max()),
        "median_physical_residual": float(np.median(residual)),
        "split_and_pool_overlaps": overlaps,
        "model_training_used": False, "test_used_for_selection": False,
        "source_sha256": {"config": sha(config_path),
                          "original_dataset": sha(dataset_path),
                          "prior_extra_labels": sha(prior_path),
                          "labels": sha(labels_path),
                          "code": sha(Path(__file__))},
        "scope": "Fresh same-distribution 10000-label training-size Heat generation cost with 16 solver workers. This is a proxy for historical training-label construction time, not a replay of the original generation clock."
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = measure(args.workspace, args.config)
    print(json.dumps({key: report[key] for key in
                      ("status", "count", "wall_sec", "max_physical_residual")}, indent=2))


if __name__ == "__main__":
    main()
