"""Generate and audit the locked IEEE nominal-call-matched label pool."""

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
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in rows}


def run(root: Path, config_path: Path) -> dict:
    root, config_path = root.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_E05_IEEE_EQUAL_NOMINAL_CALLS_V3" or
            config["system"] != "ieee118_acpf" or
            config["label_count"] != 32768 or
            config["nominal_calls_per_label"] * config["label_count"] !=
            config["geometry_nominal_solver_calls"] or
            config["solver_workers"] != 8 or
            config["test_used_for_selection"] or
            config["paper_faithful_claim_allowed"]):
        raise ValueError("equal-nominal-call config is not locked")
    cost_path = root / config["geometry_cost_audit"]
    cost = json.loads(cost_path.read_text())
    if cost["summary"]["fresh_solver_calls"] != config["geometry_nominal_solver_calls"]:
        raise ValueError("geometry call count differs from locked source")
    data_path = root / config["base_dataset"]
    old_path = root / config["prior_extra_label_pool"]
    output = root / config["output_path"]
    labels_path = output / "labels.npz"
    if labels_path.exists():
        raise FileExistsError("v3 label pool already exists; audit it instead of regenerating")
    with np.load(data_path, allow_pickle=False) as base:
        original_q = base["q"]
        splits = {name: base[name].astype(int) for name in ("train", "val", "test")}
        retained = base["retained_output_indices"].astype(int)
        removed = base["removed_output_indices"].astype(int)
        fixed = base["fixed_output_values"]
    with np.load(old_path, allow_pickle=False) as old:
        old_q = old["q"]
    system = make_system("ieee118_acpf")
    rng = np.random.default_rng(config["sampler_seed"])
    count, workers = config["label_count"], config["solver_workers"]
    scale = rng.uniform(0.85, 1.15, (count, 1))
    eps = rng.uniform(-0.05, 0.05, (count, system.parameter_dimension))
    q = scale * (1.0 + eps)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        z = np.concatenate(list(pool.map(
            _generate_chunk,
            [("ieee118_acpf", chunk) for chunk in np.array_split(q, workers)])))
    wall = time.perf_counter() - started
    if (z.shape != (count, system.state_dimension) or
            not np.isfinite(z).all() or
            not np.allclose(z[:, removed], fixed, rtol=0, atol=1e-10) or
            len(retained) != 180):
        raise ValueError("generated IEEE labels violate the physical output protocol")
    unique = row_hashes(q)
    overlaps = {name: len(unique & row_hashes(original_q[index]))
                for name, index in splits.items()}
    overlaps["prior_extra_pool"] = len(unique & row_hashes(old_q))
    if len(unique) != count or any(overlaps.values()):
        raise ValueError("generated IEEE labels overlap a protected input set")
    residual = np.array([
        np.linalg.norm(system.residual(zz, qq)) / math.sqrt(system.state_dimension)
        for qq, zz in zip(q, z)])
    if not np.isfinite(residual).all() or residual.max() > 1e-8:
        raise ValueError("generated IEEE labels contain failed or fallback solves")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(labels_path, q=q, z=z)
    report = {
        "status": "PASS_REAL_IEEE_LABELS_EQUAL_NOMINAL_CALLS_NOT_EQUAL_WALL",
        "protocol_id": config["protocol_id"], "label_count": count,
        "nominal_label_calls": count * config["nominal_calls_per_label"],
        "nominal_geometry_calls": config["geometry_nominal_solver_calls"],
        "label_wall_sec": wall,
        "geometry_wall_sec": cost["summary"]["fresh_geometry_wall_sec"],
        "label_to_geometry_wall_ratio": wall / cost["summary"]["fresh_geometry_wall_sec"],
        "max_physical_residual": float(residual.max()),
        "median_physical_residual": float(np.median(residual)),
        "split_and_pool_overlaps": overlaps,
        "test_used_for_selection": False, "paper_faithful_result": False,
        "source_sha256": {"config": sha(config_path), "geometry_cost": sha(cost_path),
                          "base_dataset": sha(data_path),
                          "prior_extra_pool": sha(old_path),
                          "labels": sha(labels_path), "code": sha(Path(__file__))},
        "scope": "Prospectively fixed call count and real solver labels. Nominal continuation calls do not price JVP factorization or linear RHS actions; measured wall time is a separate budget axis."
    }
    (output / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.config)
    print(json.dumps({key: report[key] for key in
                      ("status", "label_count", "label_wall_sec",
                       "label_to_geometry_wall_ratio", "max_physical_residual",
                       "split_and_pool_overlaps")}, indent=2))


if __name__ == "__main__":
    main()
