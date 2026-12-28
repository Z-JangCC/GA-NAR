"""Check real E05 labels, split separation, and measured budget equality."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system


SYSTEMS = ("ieee118_acpf", "nonlinear_heat_fem")
VARIANTS = ("baseline_n", "baseline_nplus", "candidate_n")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_hashes(values: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in values}


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    workspace = root.parents[1]
    labels_root = root / "rebuttal_runs/E05_EQUAL_BUDGET_LABELS"
    summary_path = labels_root / "summary.json"
    label_summary = json.loads(summary_path.read_text())
    cost_path = root / "audits/e05_v2_geometry_cost.json"
    geometry_seconds = float(json.loads(cost_path.read_text())["summary"]["fresh_geometry_wall_sec"])
    records = {row["system"]: row for row in label_summary["records"]}
    rows = []
    for system in SYSTEMS:
        dataset_path = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                        if system == "ieee118_acpf" else
                        workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz")
        label_path = labels_root / system / "labels.npz"
        source = records[system]
        if source["labels_sha256"] != sha(label_path):
            raise ValueError(f"E05 label file changed: {system}")
        with np.load(dataset_path, allow_pickle=False) as original:
            q_original = original["q"]
            split = {name: original[name].astype(int) for name in ("train", "val", "test")}
            retained = original["retained_output_indices"].astype(int) if system == "ieee118_acpf" else None
            removed = original["removed_output_indices"].astype(int) if system == "ieee118_acpf" else None
            fixed = original["fixed_output_values"] if system == "ieee118_acpf" else None
        with np.load(label_path, allow_pickle=False) as generated:
            q_extra, z_extra = generated["q"], generated["z"]
        if len(q_extra) != source["count"] or len(z_extra) != len(q_extra):
            raise ValueError(f"E05 label count changed: {system}")
        if system == "ieee118_acpf" and (z_extra.shape[1] != 181 or
                                           not np.allclose(z_extra[:, removed], fixed, atol=1e-10)):
            raise ValueError("IEEE extra labels do not match the retained-output protocol")
        system_impl = make_system(system)
        residual = np.array([
            np.linalg.norm(system_impl.residual(zz, qq)) / math.sqrt(system_impl.state_dimension)
            for qq, zz in zip(q_extra, z_extra)])
        unique = row_hashes(q_extra)
        overlaps = {name: len(unique & row_hashes(q_original[index]))
                    for name, index in split.items()}
        if (len(unique) != len(q_extra) or any(overlaps.values()) or
                not np.isfinite(residual).all() or residual.max() > 1e-8):
            raise ValueError(f"E05 generated labels fail physical or split checks: {system}")
        training = []
        for variant in VARIANTS:
            for seed in SEEDS:
                metrics_path = root / "rebuttal_runs/E05_EQUAL_BUDGET_TRAINING" / system / variant / str(seed) / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                if (metrics["dataset_sha256"] != sha(dataset_path) or
                        metrics["extra_labels_sha256"] != sha(label_path) or
                        metrics["test_used_for_selection"] or
                        metrics["extra_label_count"] != (len(q_extra) if variant == "baseline_nplus" else 0) or
                        metrics["checkpoint_sha256"] != sha(metrics_path.with_name("checkpoint.pt")) or
                        metrics["vectors_sha256"] != sha(metrics_path.with_name("predictions_test.npz"))):
                    raise ValueError(f"E05 training is not bound to checked labels: {metrics_path}")
                training.append(sha(metrics_path))
        rows.append({"system": system, "label_count": len(q_extra),
                     "label_wall_sec": float(source["wall_sec"]),
                     "geometry_wall_sec": geometry_seconds,
                     "label_to_geometry_wall_ratio": float(source["wall_sec"]) / geometry_seconds,
                     "label_solver_calls_reported": int(source["solver_calls"]),
                     "geometry_solver_calls_reported": 327680,
                     "label_to_geometry_solver_call_ratio": int(source["solver_calls"]) / 327680,
                     "max_label_residual": float(residual.max()),
                     "median_label_residual": float(np.median(residual)),
                     "duplicate_extra_inputs": len(q_extra) - len(unique),
                     "split_overlaps": overlaps,
                     "dataset_sha256": sha(dataset_path),
                     "labels_sha256": sha(label_path),
                     "training_metrics_sha256": training})
    report = {"status": "E05_EXISTING_LABELS_VALID_BUDGET_MISMATCH",
              "physical_labels_verified": True,
              "strict_equal_budget_comparison": False,
              "primary_solver_call_budget_matched": False,
              "ieee_wall_budget_matched": False,
              "test_used_for_selection": False,
              "rows": rows,
              "source_hashes": {"label_summary": sha(summary_path), "geometry_cost": sha(cost_path),
                                "code": sha(Path(__file__))},
              "scope": "Existing E05 labels and 18 training artifacts are real and split-disjoint. Their measured generation costs do not justify a strict equal-physics-budget claim."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({"status": report["status"],
                      "rows": [{key: row[key] for key in
                                ("system", "label_count", "label_wall_sec", "label_to_geometry_wall_ratio",
                                 "max_label_residual", "split_overlaps")}
                               for row in report["rows"]]}, indent=2))


if __name__ == "__main__":
    main()
