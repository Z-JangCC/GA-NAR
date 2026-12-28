"""Record measured fresh/cache costs for the IEEE v2 geometry-only build."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_time(path: Path) -> dict:
    values = {}
    for line in path.read_text().splitlines():
        key, value = line.split()
        values[key] = float(value)
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    dataset = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    geometry = root / "data_store/geometry/ieee118_acpf_v2"
    score_time = read_time(root / "audits/e05_v2_fresh_score_wall.txt")
    allocation_time = read_time(root / "audits/e05_v2_fresh_allocation_wall.txt")
    cache_score_time = read_time(root / "audits/e05_v2_cached_score_wall.txt")
    cache_allocation_time = read_time(root / "audits/e05_v2_cached_allocation_wall.txt")
    centers, scales, directions, hutchinson = 1024, 4, 8, 8
    score_responses = centers * scales * directions
    allocation_responses = centers * directions
    rows = [
        {"stage": "score", "mode": "fresh", "wall_sec": score_time["real"],
         "user_sec": score_time["user"], "centers": centers, "scales": scales,
         "directions_per_center": directions, "hutchinson_per_center": hutchinson,
         "response_score_calls": score_responses, "solver_calls": score_responses * 8,
         "jvp_factorizations": score_responses * 2,
         "linear_rhs_actions": score_responses * 2 * hutchinson,
         "status": "MEASURED_FRESH_CONSTRUCTION"},
        {"stage": "allocation", "mode": "fresh", "wall_sec": allocation_time["real"],
         "user_sec": allocation_time["user"], "centers": centers, "scales": 1,
         "directions_per_center": directions, "hutchinson_per_center": hutchinson,
         "response_score_calls": allocation_responses, "solver_calls": allocation_responses * 8,
         "jvp_factorizations": allocation_responses * 2,
         "linear_rhs_actions": allocation_responses * 2 * hutchinson,
         "status": "MEASURED_FRESH_CONSTRUCTION"},
        {"stage": "score", "mode": "cache_reuse", "wall_sec": cache_score_time["real"],
         "user_sec": cache_score_time["user"], "centers": centers, "scales": scales,
         "directions_per_center": directions, "hutchinson_per_center": hutchinson,
         "response_score_calls": 0, "solver_calls": 0, "jvp_factorizations": 0,
         "linear_rhs_actions": 0, "status": "MEASURED_CACHE_REUSE"},
        {"stage": "allocation", "mode": "cache_reuse", "wall_sec": cache_allocation_time["real"],
         "user_sec": cache_allocation_time["user"], "centers": centers, "scales": 1,
         "directions_per_center": directions, "hutchinson_per_center": hutchinson,
         "response_score_calls": 0, "solver_calls": 0, "jvp_factorizations": 0,
         "linear_rhs_actions": 0, "status": "MEASURED_CACHE_REUSE"},
    ]
    total_fresh_wall = sum(row["wall_sec"] for row in rows if row["mode"] == "fresh")
    summary = {
        "protocol": "REBUTTAL_IEEE_OUTPUT_V2_GEOMETRY_CANDIDATE",
        "status": "GEOMETRY_COST_ONLY_NOT_TRAINING_COST",
        "dataset_sha256": sha(dataset),
        "geometry_score_bank_sha256": sha(geometry / "score_bank.npz"),
        "geometry_meta_sha256": sha(geometry / "geometry.json"),
        "geometry_array_sha256": sha(geometry / "geometry.npz"),
        "score_builder_code_sha256": sha(root / "rebuttal/build_ieee_geometry_v2.py"),
        "allocation_builder_code_sha256": sha(root / "rebuttal/finalize_ieee_geometry_v2.py"),
        "recording_code_sha256": sha(Path(__file__)),
        "resource_snapshot": str(root / "audits/resources_e05_geometry_cost.json"),
        "fresh_geometry_wall_sec": total_fresh_wall,
        "fresh_solver_calls": sum(row["solver_calls"] for row in rows if row["mode"] == "fresh"),
        "fresh_jvp_factorizations": sum(row["jvp_factorizations"] for row in rows if row["mode"] == "fresh"),
        "fresh_linear_rhs_actions": sum(row["linear_rhs_actions"] for row in rows if row["mode"] == "fresh"),
        "note": "Counts are derived from the fixed response_v2 path: two endpoints, four continuation fractions, and two JVP solves per response score. No model training, validation, test inference, or GPU work is included.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    args.out.with_suffix(".json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
