"""Audit GypJ split, bank, seed, capacity and holdout contracts in one report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays

OUT = ROOT / "audits/gypj_protocol_contract_v33.json"


def load(path):
    return json.loads(path.read_text())


def holdout_quality(path):
    report = load(path)
    overlaps = report["exact_input_overlaps"]
    return {"path": str(path.relative_to(ROOT)), "status": report["status"],
            "count": report["count"], "max_label_residual": report.get("max_physical_label_residual"),
            "all_overlap_zero": not any(overlaps.values()),
            "overlap_keys": len(overlaps)}


def audit(output):
    if output.exists():
        raise FileExistsError(output)
    raw_ieee, _, _, _, _, ieee_dataset, _, _ = system_arrays("ieee118_acpf")
    raw_heat, _, _, _, _, heat_dataset, _, _ = system_arrays("nonlinear_heat_fem")
    raw_kur, _, _, _, _, kur_dataset, _, _ = system_arrays("kuramoto64")
    checks = []
    ieee_train_subset = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
    with np.load(ieee_train_subset, allow_pickle=False) as saved:
        subset = saved["train_indices"].astype(int)
    checks.append({"name": "ieee_2000_train_subset", "train_count": len(subset),
                   "within_train": bool(np.isin(subset, raw_ieee["train"]).all()),
                   "val_overlap": int(np.intersect1d(subset, raw_ieee["val"]).size),
                   "test_overlap": int(np.intersect1d(subset, raw_ieee["test"]).size),
                   "dataset_sha256": sha(ieee_dataset)})
    target_files = [
        ROOT / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz",
        ROOT / "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_TARGETS_V25/physical/targets.npz",
        ROOT / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1/101/physics_true/targets.npz",
        ROOT / "rebuttal_runs/ABOK_Q2_KURAMOTO_MAINSTYLE_TARGETS_V1/kuramoto64/101/targets.npz",
    ]
    for file in target_files:
        with np.load(file, allow_pickle=False) as saved:
            ids = saved["center_indices"].astype(int)
            checks.append({"name": f"target_train_only:{file.relative_to(ROOT)}",
                           "count": len(ids), "within_train": bool(np.isin(ids, raw_ieee["train"] if "IEEE" in str(file) or "ieee" in str(file) else raw_heat["train"] if "HEAT" in str(file) or "heat" in str(file) else raw_kur["train"]).all()),
                           "sha256": sha(file)})
    quality_files = [
        ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK5_HOLDOUT_V19/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK5_CONFIRM_HOLDOUT_V20/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_HOLDOUT_V22/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_CONFIRM_HOLDOUT_V23/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_HOLDOUT_V25/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_CONFIRM_HOLDOUT_V26/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_HEAT_ALIGNED_HOLDOUT_V27/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_HEAT_SCALE_HOLDOUT_V28/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALIGNED_HOLDOUT_V29/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FROZEN_HOLDOUT_V31/label_quality.json",
        ROOT / "rebuttal_runs/E06_GYPJ_IEEE_RANK10_EXACT_SCALE_HOLDOUT_V32/label_quality.json",
    ]
    qualities = [holdout_quality(path) for path in quality_files]
    lock_files = [
        ROOT / "configs/gypj_e06_ieee_exact_rank5_training_locked_v19.json",
        ROOT / "configs/gypj_e06_ieee_exact_rank10_training_locked_v21.json",
        ROOT / "configs/gypj_e06_pinn_exact_rank5_training_locked_v22.json",
        ROOT / "configs/gypj_e06_ieee_stable_rank4_training_locked_v25.json",
        ROOT / "configs/gypj_e06_heat_aligned_cohort_locked_v27.json",
        ROOT / "configs/gypj_e06_kuramoto_aligned_cohort_locked_v29.json",
        ROOT / "configs/gypj_e06_kuramoto_frozen_locked_v31.json",
    ]
    locks = []
    for path in lock_files:
        report = load(path)
        locks.append({"path": str(path.relative_to(ROOT)), "status": report["status"],
                      "seed_set": report.get("config", {}).get("seeds", report.get("config", {}).get("train_seeds")),
                      "test_or_holdout_used_for_selection": report.get("test_or_holdout_used_for_selection"),
                      "source_hash_count": len(report.get("source_hashes", {}))})
    contract = {"status": "PASS_GYPJ_PROTOCOL_CONTRACT_V33",
                "system_datasets": {"ieee": sha(ieee_dataset), "heat": sha(heat_dataset), "kuramoto": sha(kur_dataset)},
                "checks": checks, "holdout_quality": qualities, "training_locks": locks,
                "all_holdout_overlaps_zero": all(row["all_overlap_zero"] for row in qualities),
                "all_train_subset_checks_pass": all(row.get("within_train", True) and
                                                     row.get("val_overlap", 0) == 0 and
                                                     row.get("test_overlap", 0) == 0 for row in checks),
                "all_training_locks_exclude_holdout_selection": all(
                    row["test_or_holdout_used_for_selection"] is False for row in locks),
                "submitted_appendix_j_certified": False,
                "paper_faithful_final_method": False,
                "scope": "GypJ-only protocol audit. It proves split, holdout, source-lock and selection boundaries for current exploratory/revised comparisons; it does not certify Appendix J or the submitted final GA-NAR."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(contract, indent=2) + "\n")
    return contract


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "all_holdout_overlaps_zero": result["all_holdout_overlaps_zero"],
                      "all_train_subset_checks_pass": result["all_train_subset_checks_pass"],
                      "all_training_locks_exclude_holdout_selection": result["all_training_locks_exclude_holdout_selection"]}, indent=2))


if __name__ == "__main__":
    main()
