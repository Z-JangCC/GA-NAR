"""Generate a small real-solver E05 label pilot for cost calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate


SYSTEMS = ("ieee118_acpf", "nonlinear_heat_fem")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output: Path, count: int, seed: int) -> dict:
    output = output.resolve()
    records = []
    for index, system in enumerate(SYSTEMS):
        started = time.perf_counter()
        rng = np.random.default_rng(seed + index)
        q, z = _generate(system, count, rng)
        elapsed = time.perf_counter() - started
        system_dir = output / system
        system_dir.mkdir(parents=True, exist_ok=True)
        data_path = system_dir / "labels.npz"
        np.savez_compressed(data_path, q=q, z=z)
        # The release generator uses ten continuation solves for IEEE and four
        # homotopy solves for Heat per accepted label; retain the convention
        # explicitly so the estimate is auditable rather than implicit.
        calls_per_label = 10 if system == "ieee118_acpf" else 4
        records.append({"system": system, "count": count, "seed": seed + index,
                        "wall_sec": elapsed, "solver_calls": count * calls_per_label,
                        "solver_calls_per_label": calls_per_label,
                        "q_shape": list(q.shape), "z_shape": list(z.shape),
                        "labels_sha256": sha(data_path)})
    report = {"status": "PASS_REAL_SOLVER_E05_LABEL_PILOT_NOT_EQUAL_BUDGET_RESULT",
              "systems": list(SYSTEMS), "count_per_system": count,
              "seed": seed, "label_generation_started": True,
              "equal_budget_performance_result": False,
              "test_used_for_selection": False, "records": records,
              "claim_boundary": "Real solver label-generation pilot used only to calibrate E05 cost; labels are not merged into any training split and no performance claim is made."}
    output.mkdir(parents=True, exist_ok=True)
    (output / "pilot_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261108)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count must be positive")
    report = run(args.out, args.count, args.seed)
    print(json.dumps({"status": report["status"], "records": report["records"]}, indent=2))


if __name__ == "__main__":
    main()
