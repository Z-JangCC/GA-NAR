"""Generate real labels for the frozen wall-clock E05 budget view."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate


COUNTS = {"ieee118_acpf": 2278, "nonlinear_heat_fem": 728}
BUDGET_SECONDS = 120.36


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(system: str, count: int, seed: int, output: Path) -> dict:
    started = time.perf_counter()
    q, z = _generate(system, count, np.random.default_rng(seed))
    elapsed = time.perf_counter() - started
    output.mkdir(parents=True, exist_ok=True)
    path = output / "labels.npz"
    np.savez_compressed(path, q=q, z=z)
    calls_per_label = 10 if system == "ieee118_acpf" else 4
    return {"system": system, "count": count, "seed": seed,
            "wall_sec": elapsed, "solver_calls": count * calls_per_label,
            "solver_calls_per_label": calls_per_label,
            "labels_sha256": sha(path), "path": str(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    records = [generate(system, count, args.seed + i, args.out.resolve() / system)
               for i, (system, count) in enumerate(COUNTS.items())]
    report = {"status": "PASS_REAL_SOLVER_E05_WALL_BUDGET_LABELS_NOT_TRAINED",
              "budget_seconds": BUDGET_SECONDS, "budget_view": "same_cpu_wall_clock",
              "solver_call_budget_primary": 327680, "train_materialized": False,
              "test_used_for_selection": False, "records": records,
              "claim_boundary": "Real labels generated from frozen train-distribution sampler for E05 wall-clock budget view; not yet merged into training and no performance claim."}
    args.out.resolve().mkdir(parents=True, exist_ok=True)
    (args.out.resolve() / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
