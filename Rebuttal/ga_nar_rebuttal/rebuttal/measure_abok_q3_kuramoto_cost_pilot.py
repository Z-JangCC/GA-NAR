"""Measure original-budget Kuramoto geometry and direct inverse labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate
from ganar.nrgd.build_geometry import build_geometry
from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_hashes(array: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in array}


def run(workspace: Path, config_path: Path, output: Path) -> dict:
    workspace, config_path, output = (path.resolve() for path in
                                      (workspace, config_path, output))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_KURAMOTO_COST_PILOT_V1" or
            config["system"] != "kuramoto64" or config["label_count"] != 10000 or
            config["geometry_centers"] != 512 or config["geometry_workers"] != 16 or
            config["test_used_for_selection"] or config["paper_faithful_result"]):
        raise ValueError("Kuramoto original-budget cost lock changed")
    dataset_path, reference_path, geometry_dir, label_path = (
        workspace / config[key] for key in
        ("dataset", "reference_geometry", "geometry_output", "label_output"))
    geometry_meta_path = geometry_dir / "kuramoto64/geometry.json"
    geometry_array_path = geometry_dir / "kuramoto64/geometry.npz"
    if geometry_meta_path.exists() or label_path.exists():
        raise FileExistsError("Kuramoto cost pilot outputs already exist")
    with np.load(dataset_path, allow_pickle=False) as data:
        old_q = data["q"]
        split = {key: data[key].astype(int) for key in ("train", "val", "test")}
    system = make_system("kuramoto64")
    rng = np.random.default_rng(config["label_seed"])
    started = time.perf_counter()
    q, z = _generate("kuramoto64", config["label_count"], rng)
    label_wall = time.perf_counter() - started
    overlap = {key: len(row_hashes(q) & row_hashes(old_q[indices]))
               for key, indices in split.items()}
    residual = np.asarray([np.linalg.norm(system.residual(state, forcing)) /
                           math.sqrt(system.state_dimension)
                           for forcing, state in zip(q, z)])
    if (any(overlap.values()) or not np.isfinite(residual).all() or
            residual.max() > 1e-8):
        raise ValueError("Kuramoto inverse labels are not disjoint physical solutions")
    label_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(label_path, q=q, z=z)
    started = time.perf_counter()
    built = build_geometry("kuramoto64", root=str(geometry_dir),
                           workers=config["geometry_workers"])
    geometry_wall = time.perf_counter() - started
    reference = json.loads(reference_path.read_text())
    with np.load(geometry_array_path, allow_pickle=False) as saved:
        centers = saved["centers"]
    with np.load(workspace / config["source_release"] /
                 "data_store/geometry/kuramoto64/geometry.npz", allow_pickle=False) as saved:
        reference_centers = saved["centers"]
    projector_gap = (float(np.max(np.abs(np.asarray(built["projector"]) -
                                         np.asarray(reference["projector"]))))
                     if "projector" in built and "projector" in reference else None)
    report = {"status": "PASS_KURAMOTO_ORIGINAL_BUDGET_COST_PILOT",
              "label_count": len(q), "label_generation_wall_sec": label_wall,
              "geometry_construction_wall_sec": geometry_wall,
              "label_to_geometry_time_ratio": label_wall / geometry_wall,
              "label_max_physical_residual": float(residual.max()),
              "split_overlap_counts": overlap,
              "geometry_status": built["status"],
              "geometry_rank": built.get("rank"),
              "center_match_archived": bool(np.array_equal(centers, reference_centers)),
              "projector_max_abs_gap_archived": projector_gap,
              "source_sha256": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "reference_geometry": sha(reference_path),
                                "labels": sha(label_path),
                                "fresh_geometry_json": sha(geometry_meta_path),
                                "fresh_geometry_npz": sha(geometry_array_path),
                                "code": sha(Path(__file__))},
              "claim_boundary": "Kuramoto labels are direct inverse-construction physical solutions; equal label counts or nominal calls do not match geometry JVP effort. Pilot measured before a fixed extra-label budget comparison."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.workspace, args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
