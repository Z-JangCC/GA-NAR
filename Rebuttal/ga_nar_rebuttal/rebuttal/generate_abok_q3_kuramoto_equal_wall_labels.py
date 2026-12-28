"""Generate a locked Kuramoto inverse-construction label pool at pilot wall budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate
from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(workspace: Path, root: Path, config_path: Path, dry_run: bool) -> dict:
    workspace, root, config_path = (path.resolve() for path in
                                    (workspace, root, config_path))
    config = json.loads(config_path.read_text())
    pilot_path = root / config["cost_pilot"]
    pilot = json.loads(pilot_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_KURAMOTO_EQUAL_WALL_V1" or
            config["label_count"] != 3650000 or
            config["label_generation_chunk"] != 50000 or
            config["test_used_for_selection"] or config["paper_faithful_result"] or
            pilot["status"] != "PASS_KURAMOTO_ORIGINAL_BUDGET_COST_PILOT" or
            abs(config["label_count"] - round(
                pilot["geometry_construction_wall_sec"] /
                pilot["label_generation_wall_sec"] * pilot["label_count"] / 10000) * 10000) > 10000):
        raise ValueError("Kuramoto label budget changed")
    path = root / config["labels"]
    if path.exists():
        raise FileExistsError(path)
    if dry_run:
        return {"status": "DRY_RUN", "label_count": config["label_count"],
                "pilot_geometry_sec": pilot["geometry_construction_wall_sec"],
                "pilot_label_sec": pilot["label_generation_wall_sec"]}
    dataset_path = workspace / config["source_release"] / "data_store/processed/kuramoto64/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as dataset:
        old_q = dataset["q"]
        split = {key: dataset[key].astype(int) for key in ("train", "val", "test")}
    n = config["label_count"]
    system = make_system("kuramoto64")
    q = np.empty((n, system.parameter_dimension), dtype=np.float64)
    z = np.empty((n, system.state_dimension), dtype=np.float64)
    rng = np.random.default_rng(config["label_seed"])
    started = time.perf_counter()
    for start in range(0, n, config["label_generation_chunk"]):
        stop = min(start + config["label_generation_chunk"], n)
        q[start:stop], z[start:stop] = _generate("kuramoto64", stop - start, rng)
    generation_sec = time.perf_counter() - started
    old_hashes = {hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()
                  for row in old_q}
    overlap = 0
    seen = set()
    for row in q:
        digest = hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()
        overlap += digest in old_hashes
        if digest in seen:
            raise ValueError("Duplicate Kuramoto extra label")
        seen.add(digest)
    if overlap:
        raise ValueError("Kuramoto extra labels overlap original split")
    max_residual = 0.0
    for start in range(0, n, 1024):
        stop = min(start + 1024, n)
        theta = np.concatenate((z[start:stop], np.zeros((stop - start, 1))), axis=1)
        force = np.sum(system.A[:63] * np.sin(
            theta[:, :63, None] - theta[:, None, :]), axis=2)
        residual = (q[start:stop] - force) / math.sqrt(system.state_dimension)
        max_residual = max(max_residual, float(np.max(np.linalg.norm(residual, axis=1))))
    if max_residual > 1e-8:
        raise ValueError("Kuramoto physical labels fail full residual check")
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    np.savez(path, q=q, z=z)
    serialization_sec = time.perf_counter() - started
    report = {"status": "PASS_KURAMOTO_EQUAL_WALL_LABELS_PHYSICAL_AND_DISJOINT",
              "label_count": n, "generation_wall_sec": generation_sec,
              "serialization_wall_sec": serialization_sec,
              "generation_to_geometry_ratio": generation_sec / pilot["geometry_construction_wall_sec"],
              "max_physical_residual": max_residual,
              "original_split_overlaps": overlap,
              "duplicate_count": 0,
              "inverse_construction": True,
              "test_used_for_selection": False,
              "source_sha256": {"config": sha(config_path), "pilot": sha(pilot_path),
                                "dataset": sha(dataset_path), "labels": sha(path),
                                "code": sha(Path(__file__))},
              "claim_boundary": config["scope"]}
    quality_path = root / config["label_quality"]
    quality_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = run(args.workspace, args.root, args.config, args.dry_run)
    print(json.dumps({key: result[key] for key in result
                      if key in ("status", "label_count", "generation_wall_sec",
                                 "generation_to_geometry_ratio", "max_physical_residual")}, indent=2))


if __name__ == "__main__":
    main()
