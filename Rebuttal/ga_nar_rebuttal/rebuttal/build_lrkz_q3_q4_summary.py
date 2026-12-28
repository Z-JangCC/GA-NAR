"""Assemble a compact, hash-bound Q3/Q4 audit for author review."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    coverage_path = root / "audits/coverage_e07.csv"
    q3_path = root / "audits/lrkz_q3_selection_exact.json"
    active_path = root / "audits/lrkz_q4_active_pi_target_verification.json"
    random_path = root / "audits/lrkz_q4_random_projector_training_verification.json"
    intervention_path = root / "audits/lrkz_q4_pi_intervention_verification.json"
    with coverage_path.open(newline="") as stream:
        coverage = list(csv.DictReader(stream))
    q3 = json.loads(q3_path.read_text())
    active = json.loads(active_path.read_text())
    random = json.loads(random_path.read_text())
    intervention = json.loads(intervention_path.read_text())
    if len(coverage) != 18 or q3["selected_count"] != 7 or q3["unselected_count"] != 11:
        raise ValueError("Q3 coverage is incomplete")
    rows = [{
        "system": r["system"], "activation": r["activation"],
        "selected_h7": r["selected_h7"] == "True",
        "mse_reduction_mean": float(r["main_paired_mse_reduction_mean"]),
        "mse_reduction_sd": float(r["main_paired_mse_reduction_sample_sd"]),
        "mse_seed_wins": int(r["main_mse_seed_wins"]),
        "replayed_residual_reduction_mean": float(r["main_replayed_residual_reduction_mean"]),
        "replayed_residual_reduction_sd": float(r["main_replayed_residual_reduction_sample_sd"]),
        "residual_seed_wins": int(r["main_residual_seed_wins"]),
        "protocol": "LEGACY_MAIN_RIDGE",
    } for r in coverage]
    result = {
        "status": "LRKZ_Q3_Q4_COMBINED_AUDIT_AUTHOR_REVIEW_ONLY",
        "q3": {
            "rows": rows,
            "selected_mean_mse_reduction": q3["metrics"]["mse_reduction"]["selected_mean"],
            "unselected_mean_mse_reduction": q3["metrics"]["mse_reduction"]["unselected_mean"],
            "selected_mean_residual_reduction": q3["metrics"]["corrected_residual_reduction"]["selected_mean"],
            "unselected_mean_residual_reduction": q3["metrics"]["corrected_residual_reduction"]["unselected_mean"],
            "same_system_count_subset_tail_mse": q3["metrics"]["mse_reduction"]["exact_subset_tail"]["same_system_counts"],
            "same_system_count_subset_tail_residual": q3["metrics"]["corrected_residual_reduction"]["exact_subset_tail"]["same_system_counts"],
            "selection_rule_recovered": False,
        },
        "q4": {
            "frozen_pi_intervention": {k: intervention[k] for k in ("status", "jobs", "appendix_j_certified")},
            "active_uniform_pi": {k: active[k] for k in ("status", "mean_uniform_minus_physical_mse", "mean_uniform_minus_physical_residual", "physical_target_mse_wins", "physical_target_residual_wins", "physical_target_external_pi_hellinger_wins")},
            "active_random_projector": {k: random[k] for k in ("status", "mean_random_minus_physical_mse", "mean_random_minus_physical_residual", "physical_mse_wins", "physical_residual_wins")},
            "claim_boundary": "Physical projection has consistent residual support in the active random-projector cohort, while MSE ordering is mixed; all Q4 results remain exploratory under an uncertified Appendix J gate.",
        },
        "source_hashes": {key: sha(path) for key, path in {
            "coverage": coverage_path, "q3_selection": q3_path,
            "active_uniform_pi": active_path, "random_projector": random_path,
            "frozen_intervention": intervention_path}.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "q3_rows": len(rows), "q4_controls": 3}, indent=2))


if __name__ == "__main__":
    main()
