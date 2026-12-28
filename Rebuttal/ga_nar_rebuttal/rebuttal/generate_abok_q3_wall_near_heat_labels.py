"""Generate and validate the locked 22000-label Heat wall-near pool."""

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


def generate(workspace: Path, config_path: Path, dry_run: bool) -> dict:
    workspace, config_path = workspace.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    spec = config["systems"]["nonlinear_heat_fem"]
    if (config["protocol_id"] != "ABOK_Q3_WALL_NEAR_CAPACITY_V1" or
            spec["label_count"] != 22000 or spec["solver_workers"] != 16 or
            config["train_seeds"] != [0, 1, 2] or
            config["test_used_for_selection"] or config["paper_faithful_result"]):
        raise ValueError("Heat wall-near label protocol changed")
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    dataset_path = release / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    prior_path = root / "rebuttal_runs/E05_HEAT_EQUAL_SOLVER_LABELS_V1/labels.npz"
    cost_path = root / spec["geometry_cost"]
    cost = json.loads(cost_path.read_text())
    if (cost["status"] != "E05_HEAT_FRESH_GEOMETRY_COST_V2_MEASURED" or
            cost["geometry_status"] != "resolved" or
            cost["test_used_for_budget_selection"]):
        raise ValueError("Heat geometry cost source changed")
    output_path = root / spec["labels"]
    if output_path.exists():
        raise FileExistsError(f"Locked label output exists: {output_path}")
    system = make_system("nonlinear_heat_fem")
    rng = np.random.default_rng(spec["sampler_seed"])
    q = rng.uniform(-1, 1, (spec["label_count"], system.parameter_dimension))
    with np.load(dataset_path, allow_pickle=False) as original:
        existing_q = original["q"]
        split_indices = {name: original[name].astype(int) for name in ("train", "val", "test")}
    with np.load(prior_path, allow_pickle=False) as prior:
        prior_q = prior["q"]
    hashes = row_hashes(q)
    overlaps = {name: len(hashes & row_hashes(existing_q[index]))
                for name, index in split_indices.items()}
    overlaps["prior_extra_labels"] = len(hashes & row_hashes(prior_q))
    if len(hashes) != len(q) or any(overlaps.values()):
        raise ValueError("Wall-near labels overlap existing data or each other")
    if dry_run:
        return {"status": "DRY_RUN", "label_count": len(q),
                "solver_workers": spec["solver_workers"],
                "overlaps": overlaps, "geometry_wall_sec": cost["fresh_geometry_wall_sec"]}
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=spec["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(
            _generate_chunk,
            [("nonlinear_heat_fem", part) for part in
             np.array_split(q, spec["solver_workers"])])))
    wall = time.perf_counter() - started
    if z.shape != (len(q), system.state_dimension) or not np.isfinite(z).all():
        raise ValueError("Heat wall-near label generation incomplete")
    residual = np.asarray([
        np.linalg.norm(system.residual(zz, qq)) / math.sqrt(system.state_dimension)
        for qq, zz in zip(q, z)])
    if not np.isfinite(residual).all() or residual.max() > 1e-8:
        raise ValueError("Heat wall-near label pool contains failed solver outputs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, q=q, z=z)
    report = {"status": "PASS_HEAT_WALL_NEAR_LABELS_PHYSICS_AND_SPLITS",
              "protocol_id": config["protocol_id"], "label_count": len(q),
              "solver_workers": spec["solver_workers"],
              "label_wall_sec": wall,
              "geometry_wall_sec": cost["fresh_geometry_wall_sec"],
              "label_to_geometry_wall_ratio": wall / cost["fresh_geometry_wall_sec"],
              "nominal_continuation_calls": len(q) * 4,
              "max_physical_residual": float(residual.max()),
              "median_physical_residual": float(np.median(residual)),
              "split_and_pool_overlaps": overlaps,
              "test_used_for_selection": False,
              "source_sha256": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "prior_pool": sha(prior_path), "geometry_cost": sha(cost_path),
                                "labels": sha(output_path), "code": sha(Path(__file__))}}
    (output_path.parent / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = generate(args.workspace, args.config, args.dry_run)
    print(json.dumps(report if args.dry_run else
                     {key: report[key] for key in
                      ("status", "label_count", "label_wall_sec",
                       "label_to_geometry_wall_ratio", "max_physical_residual")}, indent=2))


if __name__ == "__main__":
    main()
