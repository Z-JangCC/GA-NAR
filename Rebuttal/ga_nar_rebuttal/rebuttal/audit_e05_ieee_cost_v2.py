"""Verify the prospective IEEE cost-calibration labels before training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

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


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/e05_ieee_cost_calibration_v2.json"
    label_root = root / "rebuttal_runs/E05_IEEE_LABEL_COST_V2"
    summary_path, label_path = label_root / "summary.json", label_root / "labels.npz"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    summary = json.loads(summary_path.read_text())
    config = json.loads(config_path.read_text())
    if (summary["status"] != "E05_IEEE_COST_CALIBRATION_LABELS_GENERATED_NOT_EVALUATED" or
            summary["labels_sha256"] != sha(label_path) or
            summary["config_sha256"] != sha(config_path) or
            summary["label_count"] != config["label_count"] or
            summary["sampler_seed"] != config["sampler_seed"] or
            summary["solver_workers"] != config["solver_workers"] or
            summary["training_started"] or summary["test_used_for_selection"]):
        raise ValueError("IEEE v2 label generation is not bound to the frozen config")
    with np.load(label_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        original_q = dataset["q"]
        split = {name: dataset[name].astype(int) for name in ("train", "val", "test")}
        removed = dataset["removed_output_indices"].astype(int)
        fixed = dataset["fixed_output_values"]
    if (q.shape != (20000, 99) or z.shape != (20000, 181) or
            not np.isfinite(q).all() or not np.isfinite(z).all() or
            not np.allclose(z[:, removed], fixed, rtol=0, atol=1e-10)):
        raise ValueError("IEEE v2 labels violate the physical output protocol")
    unique = row_hashes(q)
    overlap = {name: len(unique & row_hashes(original_q[index]))
               for name, index in split.items()}
    if len(unique) != len(q) or any(overlap.values()):
        raise ValueError("IEEE v2 labels overlap an existing data split")
    system = make_system("ieee118_acpf")
    residual = np.array([np.linalg.norm(system.residual(zz, qq)) /
                         math.sqrt(system.state_dimension)
                         for qq, zz in zip(q, z)])
    if not np.isfinite(residual).all() or residual.max() > 1e-8:
        raise ValueError("IEEE v2 labels contain failed or fallback solves")
    report = {"status": "E05_IEEE_V2_REAL_LABELS_QUALITY_VERIFIED",
              "count": len(q), "solver_workers": summary["solver_workers"],
              "label_wall_sec": summary["label_wall_sec"],
              "geometry_reference_wall_sec": summary["geometry_reference_wall_sec"],
              "label_to_geometry_wall_ratio": summary["label_to_geometry_wall_ratio"],
              "nominal_continuation_solver_calls": summary["nominal_continuation_solver_calls"],
              "geometry_solver_calls": 327680,
              "max_physical_residual": float(residual.max()),
              "median_physical_residual": float(np.median(residual)),
              "duplicate_extra_inputs": len(q) - len(unique),
              "split_overlaps": overlap,
              "test_used_for_selection": False,
              "budget_claim_certified": False,
              "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                                "labels": sha(label_path), "original_dataset": sha(dataset_path),
                                "code": sha(Path(__file__))},
              "scope": "Real, solver-validated labels generated under a fixed sampler and eight-worker execution. Realized costs are reported continuously; no exact budget or model benefit claim is inferred."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({key: report[key] for key in
                      ("status", "count", "label_wall_sec", "label_to_geometry_wall_ratio",
                       "max_physical_residual", "split_overlaps")}, indent=2))


if __name__ == "__main__":
    main()
