"""Prepare, but do not fabricate, the E05 equal-physics-budget control."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    cost_path = root / "audits/e05_v2_geometry_cost.json"
    cost = json.loads(cost_path.read_text())
    summary = cost["summary"]
    budget_calls = int(summary["fresh_solver_calls"])
    systems = ("ieee118_acpf", "nonlinear_heat_fem")
    # Primary budget convention: one newly generated supervised label consumes
    # one real solver call. This is a target, not an invented label count.
    pilot_path = root / "rebuttal_runs/E05_LABEL_PILOT/pilot_summary.json"
    pilot = json.loads(pilot_path.read_text()) if pilot_path.exists() else None
    pilot_verified = bool(pilot and pilot.get("status") == "PASS_REAL_SOLVER_E05_LABEL_PILOT_NOT_EQUAL_BUDGET_RESULT")
    labels_path = root / "rebuttal_runs/E05_EQUAL_BUDGET_LABELS/summary.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else None
    labels_verified = bool(labels and labels.get("status") == "PASS_REAL_SOLVER_E05_WALL_BUDGET_LABELS_NOT_TRAINED")
    training_path = root / "audits/e05_equal_budget_training_verification.json"
    training = json.loads(training_path.read_text()) if training_path.exists() else None
    training_verified = bool(training and training.get("status") == "PASS_18_EXPLORATORY_E05_COST_MISMATCH_TRAINING")
    validity_path = root / "audits/e05_label_validity_budget.json"
    validity = json.loads(validity_path.read_text()) if validity_path.exists() else None
    validity_verified = bool(validity and validity.get("status") == "E05_EXISTING_LABELS_VALID_BUDGET_MISMATCH")
    materialized = {"ieee118_acpf": 2278, "nonlinear_heat_fem": 728} if training_verified else {}
    report = {
        "status": ("E05_REAL_LABEL_TRAINING_COMPLETE_BUDGET_MISMATCH" if training_verified and validity_verified else
                   "E05_EQUAL_BUDGET_LABELS_READY_TRAINING_PENDING" if labels_verified else
                   "E05_EQUAL_BUDGET_PERFORMANCE_BLOCKED_SPLIT_NOT_LOCKED" if pilot_verified else
                   "E05_EQUAL_BUDGET_BLOCKED_NO_LOCKED_LABEL_GENERATOR"),
        "protocol": summary["protocol"],
        "systems_targeted": list(systems),
        "primary_budget_unit": "real_solver_call",
        "geometry_budget_solver_calls": budget_calls,
        "target_extra_labels_delta_n": None,
        "label_generation_started": pilot_verified,
        "extra_labels_materialized": sum(materialized.values()),
        "pilot_verified": pilot_verified,
        "labels_verified": labels_verified,
        "labels_summary_sha256": sha(labels_path) if labels_verified else None,
        "labels_train_materialized": training_verified,
        "training_verified": training_verified,
        "training_summary_sha256": sha(training_path) if training_verified else None,
        "label_validity_budget_sha256": sha(validity_path) if validity_verified else None,
        "strict_equal_budget_comparison": False,
        "extra_labels_materialized_by_system": materialized,
        "pilot_summary_sha256": sha(pilot_path) if pilot_verified else None,
        "estimated_equal_budget_labels": ({row["system"]: budget_calls // row["solver_calls_per_label"]
                                            for row in pilot["records"]} if pilot_verified else None),
        "train_baseline_n": {"ieee118_acpf": 20000, "nonlinear_heat_fem": 10000} if training_verified else None,
        "train_plus_delta_n": {"ieee118_acpf": 22278, "nonlinear_heat_fem": 10728} if training_verified else None,
        "ga_nar_training_started": False,
        "test_used_for_selection": False,
        "leakage_check": "PASS_EXACT_TRAIN_VAL_TEST_DISJOINT" if validity_verified else "NOT_RUN",
        "reason": ("Real labels and 18 paired runs are verified, but IEEE label generation used only 10.96% of measured geometry wall time and both systems used fewer solver calls; these results are not a strict equal-budget comparison."
                   if training_verified and validity_verified else
                   "Real wall-clock-budget labels are generated and hash-bound, but no paired training run has consumed them yet; original test data remains untouched."
                   if labels_verified else
                   "A real solver label pilot is verified, but no locked new split and paired training protocol exists; pilot labels are not merged into training and no equal-budget performance result is claimed."
                   if pilot_verified else
                   "The repository has measured geometry cost but no locked, hash-bound generator and split manifest for new supervised labels. No existing train/val/test row was repurposed as an extra label."),
        "cost_source_sha256": sha(cost_path),
        "scope": "E05 exploratory training and cost audit; no valid strict equal-budget or paper-faithful GA-NAR performance claim.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.root, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
