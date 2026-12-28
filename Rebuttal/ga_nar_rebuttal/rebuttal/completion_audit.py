"""Requirement-level completion audit for the rebuttal execution plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def exists(root: Path, *paths: str) -> bool:
    return all((root / path).exists() for path in paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    status = json.loads((root / "status.json").read_text())
    gate = status["ieee_v2_geometry_gate"]
    source_checks = status.get("split_checks", [])
    g0_verified = (status.get("manifest_mismatches") == 0 and len(source_checks) == 3 and
                   all(row.get("split_disjoint") and row.get("split_complete") and
                       row.get("q_mean_train_only") and row.get("z_mean_train_only") and
                       row.get("geometry_centers_train_only") and
                       row.get("geometry_center_duplicate_ids") == 0
                       for row in source_checks))
    e01_verified = (status.get("main_table3_checkpoints_replayed") == 108 and
                    status.get("h7_checkpoints_replayed") == 84 and
                    status.get("h7_vector_verification") == "PASS")
    new_geometry_verified = (gate.get("independent_verification", {}).get("status") ==
                             "PASS_INDEPENDENT_CHUNKS_AND_PHYSICS_SPOT_CHECKS")
    signal = status.get("ieee_v2_jvp_signal") or {}
    v2_signal_verified = (signal.get("status") == "PASS_V2_JVP_VECTORS_RATIOS_AND_SPOT_CHECKS" and
                          signal.get("centers") == 1024 and signal.get("ratio_rows") == 8 and
                          signal.get("gate_status") == "FAIL_NECESSARY_CRITERIA" and
                          signal.get("appendix_j_certificate") is False)
    dry_run = status.get("e03_dry_run") or {}
    preflight = status.get("e03_execute_preflight") or {}
    e03_guard_verified = (dry_run.get("status") == "INVALID" and
                          dry_run.get("listed_jobs") == 84 and
                          preflight.get("jobs_started") == 0)
    checks = [
        {"requirement": "G0/E00 source inventory and provenance", "status": "PASS" if g0_verified else "UNVERIFIED",
         "evidence": ["source_inventory.csv", "audits/source_roles.md",
                      "audits/project_inventory.md", "audits/manuscript_figure_lineage.json",
                      "audits/appendix_plot_inputs.json",
                      "audits/appendix_b_rerender_verification.json",
                      "audits/appendix_c_quintile_lineage.json",
                      "audits/appendix_c_probe_bin_verification.json"],
         "reason": "Source inventory hashes and four historical project roles are recorded. Five of six Appendix B PNGs rerender byte-identically. Appendix C's 100 points match 300 original rows, and all cached per-probe vectors regroup to those bins; physical probe solutions are not independently recomputed."},
        {"requirement": "E01 Table 3/9/10 replay and reconciliation", "status": "PASS_WITH_DRAFT_CORRECTION" if e01_verified else "UNVERIFIED",
         "evidence": ["audits/reconciliation.md", "audits/table3_replayed_all.csv",
                      "audits/h7_replay_verification.json", "audits/h7_capacity_fairness.json",
                      "outputs/result_tables"],
         "reason": "Legacy replay and numeric lineage are complete; all seven H7 capacity comparisons have unmatched trainable parameters. Manuscript correction remains author-review only."},
        {"requirement": "G1 paper-faithful method contract", "status": status["gates"]["G1"],
         "evidence": ["configs/model_contract.json", "configs/development_hyperparameters.json", "audits/locked_candidate_verification.json", "audits/e02_structural_train_smoke.json", "tests/test_model_contract.py", "audits/e04j_exact_trace_v7_verification.json", "audits/e04j_exact_targets_v8_verification.json", "audits/g1_revised_supervision_v9_verification.json", "audits/g1_ieee_holdout_v10_quality.json", "audits/g1_physics_training_v10_verification.json", "audits/g1_holdout_v10_verification.json", "tests/test_torch_ieee_residual.py"],
         "reason": "The Eq9-14 prediction path is active and a revised exact-trace estimator supplies 1024 train-only rho/pi targets. V9 auxiliary supervision learns them but has mixed MSE/residual outcomes. A new 2000-label real-solver holdout evaluates frozen V9/V10 checkpoints: adding a differentiable AC residual loss lowers mean physical residual from 0.01579 to 0.01109 while increasing MSE from 1.737e-5 to 1.793e-5. The full Appendix J gate remains failed, so these revised models cannot be certified as paper-faithful Full GA-NAR."},
        {"requirement": "G2 locked paired protocol", "status": status["gates"]["G2"],
         "evidence": ["configs/locked_manifest.json", "audits/E03_dry_run.json", "rebuttal_runs/E03/preflight/failed_run.json"],
         "reason": "The manifest remains prelocked because the retained IEEE protocol and geometry gate are unresolved; the train-only random-projector allocation bank is now prepared, but it does not certify the failed gate.",
         "preflight_guard_verified": e03_guard_verified},
        {"requirement": "E04-J final Appendix J gate", "status": status["gates"]["E04_J_FINAL"],
         "evidence": ["audits/gate_j_summary.csv", "data_store/geometry/ieee118_acpf_v2/gate_summary.json",
                      "audits/ieee_v2_geometry_verification.json",
                      "audits/ieee_v2_scale_sensitivity.json",
                      "audits/ieee_v3_4096_diagnostic.json",
                      "audits/e04j_direction_independent_signal.json",
                      "audits/e04j_budget_pilot_verification.json",
                      "audits/e04j_ieee_spectral_diagnostic.json",
                      "audits/e04j_direction_v3_verification.json",
                      "audits/e04j_rank_sensitivity_v3.json",
                      "audits/e04j_rank_holdout_v4_verification.json",
                      "audits/e04j_allocation_rank_v5_verification.json",
                      "audits/e04j_allocation_direction_v6_verification.json",
                      "audits/e04j_signal_formula_sensitivity.json",
                      "audits/e04j_exact_trace_v7_verification.json",
                      "audits/e04j_exact_targets_v8_verification.json",
                      "data_store/geometry/ieee118_acpf_v2/random_projector_allocation.json",
                      "audits/ieee_v2_jvp_signal/gate_supplement_jvp.csv",
                      "audits/ieee_v2_jvp_signal/verification.json"],
         "reason": "Legacy and v2 gates fail necessary criteria; v2 failures are " + ", ".join(gate["necessary_failed_metrics"]) + ". On a new 1024-center bank, 256 directions bring E_proj below 0.25. The original 90%-mass rank still fails Q_sub; a post hoc 80%-mass rule reaches Q_sub=0.908 on a disjoint train-center bank but is a revised-method hypothesis, not the submitted gate. With 64 independent Hutchinson probes and up to 64 allocation directions, S_pi remains 0; even a non-submitted covariance sensitivity is below 2. Full Appendix J and rho/pi supervision remain uncertified.",
         "independent_geometry_verification": new_geometry_verified,
         "v2_jvp_signal_verified": v2_signal_verified},
        {"requirement": "E03 physical-origin attribution", "status": "BLOCKED",
         "evidence": ["configs/experiment_matrix.csv", "audits/E03_dry_run.json", "rebuttal_runs/E03/preflight/failed_run.json", "audits/e03_exploratory_verification.json", "audits/e03_locked_development_verification.json", "audits/e03_mse_residual_verification.json"],
         "reason": "Both 27-job exploratory E03 matrices now have paired MSE and physical residual replays. Results are mixed: random projection beats physical projection in some systems. The scientific attribution claim remains blocked until G1, G2 and the final geometry gate are satisfied.",
         "preflight_guard_verified": e03_guard_verified},
        {"requirement": "E04-R center resampling", "status": "BLOCKED",
         "evidence": ["FINAL_REBUTTAL_CHECKLIST.md", "BLOCKERS.md",
                      "audits/e04_archived_bank_inventory.json",
                      "audits/e04_bank_prep_verification.json",
                      "audits/e04_response_prep_verification.json",
                      "audits/e04_response_overlap.json",
                      "audits/e04r_exploratory_verification.json",
                      "audits/e04r_residual_verification.json",
                      "audits/e04r_rank_aligned_v1.json",
                      "outputs/result_tables/rebuttal_e04r_rank_aligned_v1.csv",
                      "audits/e04r_common_probe_verification.json",
                      "rebuttal_runs/E04_R_COMMON_PROBE_V1/summary.json"],
         "reason": "Three independent train-only banks per system and 27 candidate-model runs report MSE and physical residual by bank and train seed. Selected ranks differ, so the original equal-rank normalized overlap is undefined; post hoc min-rank overlap is descriptive only. Shared train-only rho/pi probes now report bank agreement with physical spot checks, but remain exploratory. Paper-faithful model-level stability awaits G1/G2 and the final gate."},
        {"requirement": "E05 cost accounting", "status": "PARTIAL",
         "evidence": ["audits/e05_v2_geometry_cost.json", "audits/cost_ledger_partial.csv", "audits/e05_equal_budget_preflight.json", "audits/e05_label_validity_budget.json", "rebuttal_runs/E05_LABEL_PILOT/pilot_summary.json", "rebuttal_runs/E05_EQUAL_BUDGET_LABELS/summary.json", "audits/e05_equal_budget_training_verification.json", "configs/e05_ieee_cost_calibration_v2.json", "audits/e05_ieee_cost_v2_quality.json", "audits/e05_ieee_cost_v2_training.json", "configs/e05_heat_geometry_cost_v2.json", "audits/e05_heat_geometry_cost_verification.json", "audits/e05_heat_equal_solver_label_quality.json", "audits/e05_heat_equal_solver_training_verification.json", "audits/dual_metric_result_table_v2.json"],
         "reason": "IEEE's prospective 20000-label cohort is close on wall time (113.12 versus 120.36 s) but unmatched in nominal solver calls. Heat's corrected 512-center geometry costs 208.85 s; 40960 prospective real labels exactly match 163840 nominal continuation calls but take 421.33 s. Across three paired Heat seeds, added labels improve both MSE (8.69e-7 versus 2.68e-5) and physical residual (2.04e-5 versus 1.32e-4) relative to the validation-locked candidate. The first Heat timing used a fallback protocol and is excluded; complete inference/JVP accounting and paper-faithful geometry benefit remain absent."},
        {"requirement": "E06 stronger baselines", "status": "PENDING",
         "evidence": ["FINAL_REBUTTAL_CHECKLIST.md", "EVIDENCE_CARD_GYPJ.md",
                      "audits/e06_asset_readiness.json",
                      "audits/e06_fno_vector_verification.json",
                      "audits/e06_exploratory_verification.json",
                      "audits/e06_fno_exploratory_verification.json",
                      "audits/e06_first_matrix_warm_start_audit.json",
                      "audits/e06_mse_residual_verification.json",
                      "audits/e06_matched_controls_verification.json"],
         "reason": "The first 27-run matrix lacked 18 paired PM warm starts. A replacement 27-run representative matrix and 18 capacity-matched control runs now report paired MSE and physical residual with exact warm anchors; parameter gaps are under 0.05%. Legacy GANR improves both metrics on IEEE and Heat but loses to both matched controls on Kuramoto. Its anchor-only path and failed geometry gate still prevent a paper-faithful three-system claim."},
        {"requirement": "E07 robust statistics", "status": "REPLAYED_LEGACY_DESCRIPTIVE",
         "evidence": ["audits/e07_robustness.json", "audits/e07_robustness_cell_rows.csv",
                      "audits/dual_metric_result_table.json",
                      "outputs/result_tables/rebuttal_exploratory_dual_metrics_v1.csv",
                      "audits/dual_metric_result_table_v2.json",
                      "outputs/result_tables/rebuttal_exploratory_dual_metrics_v2.csv",
                      "audits/dual_metric_result_table_v3.json",
                      "outputs/result_tables/rebuttal_exploratory_dual_metrics_v3.csv",
                      "audits/dual_metric_result_table_v4.json",
                      "outputs/result_tables/rebuttal_exploratory_dual_metrics_v4.csv",
                      "audits/e07_response_strata.json", "audits/e07_probe_alignment.json",
                      "outputs/figures/rebuttal_e07_legacy_effects.json",
                      "outputs/figures/rebuttal_e07_legacy_effects.pdf"],
         "reason": "All legacy replay cells and train-defined input-norm proxy strata are summarized; archived physical probes have no test-ID alignment, so physical-response strata remain unavailable."},
        {"requirement": "WRITE reviewer cards and response drafts", "status": "AUTHOR_REVIEW_DRAFT",
         "evidence": ["REVIEWER_EVIDENCE_MATRIX.md", "RESPONSE_DRAFTS.md",
                      "EVIDENCE_CARD_ABOK_Q1.md", "EVIDENCE_CARD_ABOK_Q2.md",
                      "EVIDENCE_CARD_LRKZ_Q2_Q4.md",
                      "EVIDENCE_CARD_LRKZ_Q3.md", "EVIDENCE_CARD_GYPJ.md",
                      "requirements-audit.txt", "audits/environment_current.json",
                      "outputs/manuscript_draft_v2/DRAFT_MANIFEST.json",
                      "outputs/manuscript_draft_v2/DRAFT_QA.json",
                      "outputs/manuscript_draft_v2/ganar_iclr2027_submission.pdf",
                      "audits/claim_support_audit.json"],
         "reason": "Drafts are complete as evidence-bounded author material; claim-support audit maps unsupported assertions to conservative wording. Submission and manuscript application remain outside this workspace."},
        {"requirement": "Author review package manifest", "status": "AUTHOR_REVIEW_DRAFT",
         "evidence": ["author_review_package_manifest.json"],
         "reason": "A single hash-bound manifest indexes the current status, audit, table, figure and v2 manuscript artifacts; it intentionally retains NOT_COMPLETE and submission_or_publication=false."},
    ]
    for check in checks:
        check["evidence_present"] = exists(root, *check["evidence"])
        if not check["evidence_present"]:
            check["status"] = "INCOMPLETE_EVIDENCE"
    finished_states = {"PASS", "PASS_WITH_DRAFT_CORRECTION", "REPLAYED_LEGACY_DESCRIPTIVE",
                       "AUTHOR_REVIEW_DRAFT"}
    overall = ("AUTHOR_REVIEW_REQUIRED" if all(check["status"] in finished_states for check in checks)
               else "NOT_COMPLETE")
    document = {"status": overall, "plan": "GA_NAR_ICLR2027_Codex_Rebuttal_Experiment_Plan",
                "gates": status["gates"], "checks": checks,
                "completion_rule": "The rebuttal project is not complete while any planned scientific experiment is blocked/pending or any gate is uncertified."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({"status": overall,
                      "counts": {state: sum(item["status"] == state for item in checks)
                                 for state in sorted({item["status"] for item in checks})}}, indent=2))


if __name__ == "__main__":
    main()
