"""Validate prospective Heat labels against the corrected geometry budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.measure_e05_heat_geometry import sha


def row_hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in rows}


def audit(workspace: Path, root: Path, output: Path) -> dict:
    workspace, root, output = workspace.resolve(), root.resolve(), output.resolve()
    config_path = root / "configs/e05_heat_equal_solver_labels_v1.json"
    config = json.loads(config_path.read_text())
    label_root = root / config["output"]
    label_path, summary_path = label_root / "labels.npz", label_root / "summary.json"
    summary = json.loads(summary_path.read_text())
    cost_path = root / "rebuttal_runs/E05_HEAT_FRESH_GEOMETRY_V2/cost_summary.json"
    cost = json.loads(cost_path.read_text())
    cost_verification_path = root / "audits/e05_heat_geometry_cost_verification.json"
    cost_verification = json.loads(cost_verification_path.read_text())
    dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/nonlinear_heat_fem/dataset.npz"
    if (summary["status"] != "E05_HEAT_EQUAL_SOLVER_LABELS_GENERATED_NOT_EVALUATED" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["labels_sha256"] != sha(label_path) or
            summary["test_used_for_selection"] or
            cost["status"] != "E05_HEAT_FRESH_GEOMETRY_COST_V2_MEASURED" or
            cost_verification["status"] != "PASS_E05_HEAT_FRESH_GEOMETRY_V2_COST_AND_TRAIN_LINEAGE" or
            cost_verification["source_hashes"]["cost_summary"] != sha(cost_path) or
            summary["nominal_label_solver_calls"] != cost["nominal_continuation_solver_calls"] or
            summary["label_count"] != cost["nominal_continuation_solver_calls"] // 4):
        raise ValueError("Heat label pool is not bound to the corrected solver-call budget")
    with np.load(label_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        existing_q = dataset["q"]
        splits = {name: dataset[name].astype(int) for name in ("train", "val", "test")}
    if (q.shape != (40960, 16) or z.shape != (40960, 529) or
            not np.isfinite(q).all() or not np.isfinite(z).all() or
            np.any(q < -1) or np.any(q > 1)):
        raise ValueError("Heat generated labels violate the input/output protocol")
    unique = row_hashes(q)
    overlap = {name: len(unique & row_hashes(existing_q[indices]))
               for name, indices in splits.items()}
    if len(unique) != len(q) or any(overlap.values()):
        raise ValueError("Heat additional labels duplicate an existing split")
    system = make_system("nonlinear_heat_fem")
    residual = np.asarray([np.linalg.norm(system.residual(state, parameter)) /
                           math.sqrt(system.state_dimension)
                           for parameter, state in zip(q, z)])
    if not np.isfinite(residual).all() or residual.max() > 1e-8:
        raise ValueError("Heat label pool contains failed physical solves")
    report = {"status": "E05_HEAT_REAL_LABELS_EQUAL_NOMINAL_SOLVER_CALLS_VERIFIED",
              "label_count": len(q),
              "nominal_label_solver_calls": summary["nominal_label_solver_calls"],
              "nominal_geometry_solver_calls": cost["nominal_continuation_solver_calls"],
              "label_wall_sec": summary["label_wall_sec"],
              "corrected_geometry_wall_sec": cost["fresh_geometry_wall_sec"],
              "corrected_label_to_geometry_wall_ratio": summary["label_wall_sec"] / cost["fresh_geometry_wall_sec"],
              "max_label_physical_residual": float(residual.max()),
              "median_label_physical_residual": float(np.median(residual)),
              "duplicate_extra_inputs": len(q) - len(unique),
              "split_overlaps": overlap,
              "primary_nominal_solver_calls_matched": True,
              "strict_wall_time_matched": False,
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "source_hashes": {"config": sha(config_path),
                                "label_summary": sha(summary_path),
                                "labels": sha(label_path),
                                "corrected_geometry_cost": sha(cost_path),
                                "cost_verification": sha(cost_verification_path),
                                "dataset": sha(dataset_path),
                                "code": sha(Path(__file__))},
              "scope": "The pre-outcome label count matches the corrected full Heat bank's nominal continuation calls exactly. The first geometry timing used a fallback protocol, so only the corrected V2 wall time is used here. Wall-clock and JVP/linear action costs are different budget views, not claimed equal."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.workspace, args.root, args.out)
    print(json.dumps({key: report[key] for key in
                      ("status", "label_count", "corrected_label_to_geometry_wall_ratio",
                       "max_label_physical_residual")}, indent=2))


if __name__ == "__main__":
    main()
