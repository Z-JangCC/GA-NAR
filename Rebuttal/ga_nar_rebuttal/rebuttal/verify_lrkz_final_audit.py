"""Requirement-level read-only verification for the LrKz evidence package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(root: Path, relative: str) -> dict:
    return json.loads((root / relative).read_text())


def verify(root: Path) -> dict:
    q1 = load(root, "audits/lrkz_q1_heat_lineage.json")
    legacy_mse = load(root, "audits/lrkz_original_main_performance_audit.json")
    legacy_residual = load(root, "audits/lrkz_legacy_residual_18.json")
    q2 = load(root, "audits/lrkz_q2_exact_trace_probe_verification.json")
    q3 = load(root, "audits/lrkz_q3_selection_exact.json")
    q4_active = load(root, "audits/lrkz_q4_active_pi_target_verification.json")
    q4_random = load(root, "audits/lrkz_q4_random_projector_training_verification.json")
    q4_intervention = load(root, "audits/lrkz_q4_pi_intervention_verification.json")
    nrgd = load(root, "audits/lrkz_nrgd_interface_summary.json")
    v20 = load(root, "rebuttal_runs/LRKZ_Q2_IEEE_ALLOCATION_NOISE_V20/summary.json")
    eq96 = load(root, "audits/lrkz_eq96_test_access.json")
    archived_gate = load(root, "audits/lrkz_q2_archived_gate_table.json")
    revised_ieee_gate = load(root, "audits/abok_v21_ieee_independent_gate_verification.json")
    nested = load(root, "audits/lrkz_v20_nested_probe_sensitivity.json")
    v21 = load(root, "audits/lrkz_h7_v21_verification.json")
    v21_table = load(root, "outputs/result_tables/lrkz_h7_revised_v21.json")
    v22 = load(root, "audits/lrkz_h7_v22_holdout_verification.json")
    v23 = load(root, "audits/lrkz_h7_v23_verification.json")
    v24 = load(root, "audits/lrkz_h7_v24_holdout_verification.json")
    v24_table = load(root, "outputs/result_tables/lrkz_h7_independent_holdout_v24.json")
    v25 = load(root, "audits/lrkz_v25_external_descriptor_verification.json")
    v26_targets = load(root, "audits/lrkz_v26_expanded_targets_verification.json")
    v26_controllers = load(root, "audits/lrkz_v26_controller_validation_verification.json")
    v27 = load(root, "audits/lrkz_v27_controller_confirmation_verification.json")
    v28 = load(root, "audits/lrkz_v28_development_verification.json")
    v29 = load(root, "audits/lrkz_v29_holdout_verification.json")
    v31 = load(root, "audits/lrkz_v31_four_variant_verification.json")
    residual_focus = load(root, "audits/lrkz_residual_focus_v31.json")
    v32 = load(root, "audits/lrkz_full18_v32_training_verification.json")
    v33_labels = load(root, "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/summary.json")
    v33 = load(root, "audits/lrkz_full18_v33_holdout_verification.json")
    v33_table = load(root, "outputs/result_tables/lrkz_full18_v33.json")
    v33_pipeline = load(root, "audits/lrkz_v32_v33_pipeline_summary.json")
    v34_targets = load(root, "audits/lrkz_ieee_revised_targets_v34_verification.json")
    v34_training = load(root, "audits/lrkz_ieee_revised_v34_training_verification.json")
    v34_mechanism = load(root, "audits/lrkz_v34_train_mechanism.json")
    v35_labels = load(root, "rebuttal_runs/LRKZ_IEEE_REVISED_HOLDOUT_V35/summary.json")
    v35 = load(root, "audits/lrkz_ieee_revised_v35_holdout_verification.json")
    v35_table = load(root, "outputs/result_tables/lrkz_ieee_revised_v35.json")
    v35_pipeline = load(root, "audits/lrkz_v34_v35_pipeline_summary.json")
    v36_training = load(root, "audits/lrkz_ieee_modulation_v36_training_verification.json")
    v36_mechanism = load(root, "audits/lrkz_v36_train_mechanism.json")
    v37_labels = load(root, "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_V37/summary.json")
    v37 = load(root, "audits/lrkz_ieee_modulation_v37_holdout_verification.json")
    v37_table = load(root, "outputs/result_tables/lrkz_ieee_modulation_v37.json")
    v37_pipeline = load(root, "audits/lrkz_v36_v37_pipeline_summary.json")
    v38_labels = load(root, "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_HOLDOUT_V38/summary.json")
    v38_evaluation = load(root, "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_EVAL_V38/summary.json")
    v38 = load(root, "audits/lrkz_ieee_descriptor_v38_verification.json")
    v38_table = load(root, "outputs/result_tables/lrkz_ieee_descriptor_v38.json")
    v39_labels = load(root, "rebuttal_runs/LRKZ_IEEE_MATCHED_HOLDOUT_V39/summary.json")
    v39_evaluation = load(root, "rebuttal_runs/LRKZ_IEEE_MATCHED_EVAL_V39/summary.json")
    v39 = load(root, "audits/lrkz_ieee_matched_shuffle_v39_verification.json")
    v39_table = load(root, "outputs/result_tables/lrkz_ieee_matched_shuffle_v39.json")
    v39_magnitude = load(root, "audits/lrkz_v39_swap_magnitude.json")
    v40_targets = load(root, "audits/lrkz_ieee_quantile_targets_v40_verification.json")
    v40_training = load(root, "audits/lrkz_ieee_quantile_v40_training_verification.json")
    v40_fit = load(root, "audits/lrkz_v40_target_fit.json")
    v41_labels = load(root, "rebuttal_runs/LRKZ_IEEE_QUANTILE_HOLDOUT_V41/summary.json")
    v41 = load(root, "audits/lrkz_ieee_quantile_v41_holdout_verification.json")
    v41_table = load(root, "outputs/result_tables/lrkz_ieee_quantile_v41.json")
    v41_pipeline = load(root, "audits/lrkz_v40_v41_pipeline_summary.json")
    v42_targets = load(root, "audits/lrkz_ieee_descriptor_probe_v42_verification.json")
    v42 = load(root, "audits/lrkz_ieee_descriptor_probe_eval_v42_verification.json")
    v42_eval = load(root, "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_PROBE_EVAL_V42/summary.json")
    v42_noise = load(root, "audits/lrkz_v42_probe_noise.json")
    v43_targets = load(root, "audits/lrkz_ieee_geometry_expansion_v43_verification.json")
    v43_v44 = load(root, "audits/lrkz_ieee_controller_v43_v44_verification.json")
    v43_predictability = load(root, "audits/lrkz_v43_pi_predictability.json")
    v45_targets = load(root, "audits/lrkz_ieee_external_geometry_v45_verification.json")
    v45 = load(root, "audits/lrkz_ieee_external_geometry_eval_v45_verification.json")
    v45_eval = load(root, "rebuttal_runs/LRKZ_IEEE_EXTERNAL_GEOMETRY_EVAL_V45/summary.json")
    v46_targets = load(root, "audits/lrkz_ieee_geometry_budget_v46_verification.json")
    v46_controller = load(root, "audits/lrkz_ieee_large_pi_v46_verification.json")
    v47_targets = load(root, "audits/lrkz_ieee_large_geometry_confirmation_v47_verification.json")
    v47 = load(root, "audits/lrkz_ieee_large_geometry_eval_v47_verification.json")
    v47_eval = load(root, "rebuttal_runs/LRKZ_IEEE_LARGE_GEOMETRY_EVAL_V47/summary.json")
    v48 = load(root, "audits/lrkz_ieee_pi_features_v48_verification.json")
    v49_targets = load(root, "audits/lrkz_ieee_neural_state_targets_v49_verification.json")
    v49 = load(root, "audits/lrkz_ieee_neural_state_pi_v49_verification.json")
    v50 = load(root, "audits/lrkz_other_systems_gate_v50_verification.json")
    v51_targets = load(root, "audits/lrkz_heat_revised_targets_v51_verification.json")
    v51_training = load(root, "audits/lrkz_heat_revised_v51_training_verification.json")
    v52_labels = load(root, "rebuttal_runs/LRKZ_HEAT_REVISED_HOLDOUT_V52/summary.json")
    v52 = load(root, "audits/lrkz_heat_revised_v52_holdout_verification.json")
    v52_table = load(root, "outputs/result_tables/lrkz_heat_revised_v52.json")
    v53_targets = load(root, "audits/lrkz_kuramoto_revised_targets_v53_verification.json")
    v53_training = load(root, "audits/lrkz_kuramoto_revised_v53_training_verification.json")
    v53_mechanism = load(root, "audits/lrkz_kuramoto_v53_mechanism.json")
    v54_correction = load(root, "audits/lrkz_v54_sampler_correction.json")
    v54_labels = load(root, "rebuttal_runs/LRKZ_KURAMOTO_REVISED_HOLDOUT_V54/summary.json")
    v54 = load(root, "audits/lrkz_kuramoto_revised_v54_holdout_verification.json")
    v54_table = load(root, "outputs/result_tables/lrkz_kuramoto_revised_v54.json")
    v55_training = load(root, "audits/lrkz_kuramoto_stronger_v55_training_verification.json")
    v55_mechanism = load(root, "audits/lrkz_kuramoto_v55_mechanism.json")
    v56_labels = load(root, "rebuttal_runs/LRKZ_KURAMOTO_STRONGER_HOLDOUT_V56/summary.json")
    v56 = load(root, "audits/lrkz_kuramoto_stronger_v56_holdout_verification.json")
    v56_table = load(root, "outputs/result_tables/lrkz_kuramoto_stronger_v56.json")
    v57_launch = load(root, "rebuttal_runs/LRKZ_IEEE_STRONGER_TRAIN_V57/launch_summary.json")
    v58_labels = load(root, "rebuttal_runs/LRKZ_IEEE_STRONGER_HOLDOUT_V58/summary.json")
    v58 = load(root, "audits/lrkz_ieee_stronger_v58_holdout_verification.json")
    v58_table = load(root, "outputs/result_tables/lrkz_ieee_stronger_v58.json")
    v60 = load(root, "audits/lrkz_kuramoto_fixed_epoch_v60_verification.json")
    v60_labels = load(root, "rebuttal_runs/LRKZ_KURAMOTO_FIXED_EPOCH_HOLDOUT_V60/summary.json")
    v63_training = load(root, "audits/lrkz_nonphysical_v63_training_verification.json")
    v64_labels = load(root, "rebuttal_runs/LRKZ_H7_NONPHYSICAL_HOLDOUT_V64/summary.json")
    v64 = load(root, "audits/lrkz_nonphysical_v64_holdout_verification.json")
    v64_table = load(root, "outputs/result_tables/lrkz_nonphysical_v64.json")
    v64_addendum = load(root, "audits/lrkz_nonphysical_addendum_v64_verification.json")
    v65_training = load(root, "audits/lrkz_equal_search_v65_training_verification.json")
    v65_selection = load(root, "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_TRAIN_V65/selection_summary.json")
    v66_labels = load(root, "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_HOLDOUT_V66/summary.json")
    v66 = load(root, "audits/lrkz_equal_search_v66_holdout_verification.json")
    v66_table = load(root, "outputs/result_tables/lrkz_equal_search_v66.json")
    v12_manifest = load(root, "outputs/manuscript_draft_v12_lrkz/LRKZ_V12_MANIFEST.json")
    response_v60 = load(root, "audits/lrkz_response_submission_v60_verification.json")
    response_v62 = load(root, "audits/lrkz_evidence_first_v62_verification.json")
    response_5000 = load(root, "audits/lrkz_submission_5000_verification.json")
    traceability_text = (root / "LRKZ_RESPONSE_TRACEABILITY_V60.md").read_text()
    response_pdf = root / "LRKZ_RESPONSE_SUBMISSION_READY_V60.pdf"
    gate_reconciliation_text = (root / "LRKZ_GATE_RECONCILIATION_V61.md").read_text()
    v11_manifest = load(root, "outputs/manuscript_draft_v11_lrkz/DRAFT_MANIFEST.json")
    v11_qa = load(root, "outputs/manuscript_draft_v11_lrkz/DRAFT_QA.json")
    manifest = load(root, "LRKZ_ARTIFACT_MANIFEST.json")
    checks = {
        "q1_lineage": q1["status"] == "LRKZ_Q1_HEAT_PER_CHECKPOINT_LINEAGE_COMPLETE" and
                      len(q1["rows"]) == 24 and
                      q1["baseline_checkpoint_sets_identical_across_protocols"] and
                      not q1["full_checkpoint_sets_identical_across_protocols"],
        "q1_original_legacy_mse_claim": legacy_mse["status"] == "PASS_LRKZ_ORIGINAL_LEGACY_18_CELL_MSE_SUPERIORITY" and
                                       len(legacy_mse["cells"]) == 18 and
                                       all(row["ganar_mse"] < row["baseline_mse"] and row["paired_mse_win_count"] == 3
                                           for row in legacy_mse["cells"]),
        "q1_legacy_residual_18_cells": legacy_residual["status"] == "PASS_LRKZ_LEGACY_MAIN_STRICT_RESIDUAL_18_CELL_AUDIT" and
                                       legacy_residual["cells"] == 18 and
                                       legacy_residual["mean_residual_wins"] == 17 and
                                       legacy_residual["seed_residual_wins"] == 49 and
                                       legacy_residual["seed_pairs"] == 54,
        "q2_inference_and_probes": q2["status"] == "PASS_LRKZ_Q2_V11_V12_EXACT_TRACE_PROBES" and
                                   all(r["all_aux_rho_better_than_constant"] and
                                       r["all_aux_pi_better_than_constant"] for r in q2["reports"]),
        "q2_nrgd_interface": nrgd["status"] == "LRKZ_Q2_NRGD_INTERFACE_SUMMARY_VERIFIED" and
                              nrgd["systems"] == 5 and nrgd["seed_rows"] == 90 and
                              nrgd["pdf_cells_verified"] == 90,
        "q2_gate_boundary": v20["status"] == "LRKZ_Q2_V20_IEEE_ALLOCATION_NOISE_PILOT_NOT_CERTIFIED" and
                            v20["S_pi"] == 0 and not v20["appendix_j_certified"],
        "q2_eq96_access": eq96["status"] == "LRKZ_EQ96_21_CHECKPOINT_TRAIN_BANK_INTERPOLATION_REPLAY" and
                          eq96["checkpoints"] == 21 and eq96["geometry_centers_train_only"] and
                          not eq96["test_targets_directly_evaluated"],
        "q2_archived_scales_ranks": archived_gate["status"] == "LRKZ_Q2_ARCHIVED_END_TO_END_GATE_TABLE_VERIFIED" and
                                    [row["rank"] for row in archived_gate["rows"]] == [10, 3, 5] and
                                    all(row["h_rho"] == row["h_pi"] == .02 and
                                        row["geometry_resolution_gate"] == "UNRESOLVED"
                                        for row in archived_gate["rows"]),
        "q2_revised_ieee_gate_boundary": revised_ieee_gate["status"] == "PASS_V21_INDEPENDENT_PHYSICAL_GATE_REPLAY" and
                                          revised_ieee_gate["numeric_gate_pass"] and
                                          revised_ieee_gate["rank"] == 4 and
                                          not revised_ieee_gate["original_appendix_j_certified"] and
                                          not revised_ieee_gate["test_used_for_selection"],
        "q2_matched_probe_sensitivity": nested["status"] == "LRKZ_V20_NESTED_HUTCHINSON_SENSITIVITY_COMPLETE" and
                                        [row["hutchinson_probes"] for row in nested["rows"]] == [8, 16, 32, 64] and
                                        all(row["submitted_S_pi"] == 0 for row in nested["rows"]),
        "q3_full_coverage": q3["selected_count"] == 7 and q3["unselected_count"] == 11 and
                             q3["metrics"]["mse_reduction"]["selected_mean"] >
                             q3["metrics"]["mse_reduction"]["unselected_mean"],
        "q4_active_control": q4_active["status"] == "LRKZ_Q4_ACTIVE_PI_TARGET_THREE_SEEDS_VERIFIED_EXPLORATORY" and
                             q4_active["all_pi_heads_active"],
        "q4_random_control": q4_random["status"] == "LRKZ_Q4_RANDOM_PROJECTOR_THREE_SEEDS_VERIFIED_EXPLORATORY" and
                             q4_random["physical_residual_wins"] == 3,
        "q4_intervention": q4_intervention["status"] == "PASS_INDEPENDENT_NINE_JOB_PI_INTERVENTION_VECTORS_AND_PHYSICS",
        "q4_full_h7_revised_matrix": v21["status"] == "LRKZ_H7_V21_63_RUNS_INDEPENDENTLY_VERIFIED_EXPLORATORY" and
                                     v21["jobs"] == 63 and v21["settings"] == 7 and
                                     len(v21["paired"]) == 42 and not v21["appendix_j_certified"] and
                                     v21_table["status"] == "LRKZ_H7_V21_COMPLETE_Q4_DESCRIPTIVE_TABLE" and
                                     v21_table["settings"] == 7 and
                                     v21_table["aggregate"]["projector_random"]["physical_residual_mean_cell_wins"] == 6 and
                                     v21_table["aggregate"]["projector_random"]["physical_mse_mean_cell_wins"] == 2,
        "q4_new_independent_holdout": v22["status"] == "PASS_LRKZ_H7_V22_63_FROZEN_MODELS_INDEPENDENT_HOLDOUT" and
                                      v22["models"] == 63 and v22["settings"] == 7 and
                                      not v22["model_selection_used_holdout"] and
                                      v22["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 6 and
                                      v22["comparisons"]["projector_random"]["physical_mse_mean_cell_wins"] == 2,
        "q4_400_epoch_matrix": v23["status"] == "LRKZ_H7_V23_63_RUNS_400E_INDEPENDENTLY_VERIFIED_EXPLORATORY" and
                               v23["jobs"] == 63 and v23["settings"] == 7 and
                               not v23["test_used_for_selection"] and not v23["appendix_j_certified"],
        "q4_new_400_epoch_holdout": v24["status"] == "PASS_LRKZ_H7_V24_63_FROZEN_MODELS_INDEPENDENT_HOLDOUT" and
                                    v24["models"] == 63 and v24["settings"] == 7 and
                                    not v24["model_selection_used_holdout"] and
                                    v24_table["status"] == "LRKZ_H7_V24_COMPLETE_INDEPENDENT_HOLDOUT_TABLE" and
                                    v24["comparisons"]["projector_random"]["physical_mse_mean_cell_wins"] == 4 and
                                    v24["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 5,
        "q2_v25_exposes_cross_system_gap": v25["status"] == "PASS_LRKZ_V25_EXTERNAL_DESCRIPTOR_PROBES" and
                                         v25["frozen_controller_replays"] == 21 and
                                         not v25["model_selection_used_probe_targets"],
        "q2_v26_expanded_train_targets": v26_targets["status"] == "PASS_LRKZ_V26_EXPANDED_TRAIN_ONLY_TARGETS" and
                                          len(v26_targets["systems"]) == 2 and
                                          all(row["centers"] == 2048 for row in v26_targets["systems"]) and
                                          not v26_targets["test_data_used"],
        "q2_v26_controller_validation": v26_controllers["status"] == "PASS_LRKZ_V26_SIX_CONTROLLER_VALIDATION_REPLAYS" and
                                        v26_controllers["models"] == 6 and
                                        v26_controllers["all_rho_better_than_constant"] and
                                        v26_controllers["all_pi_better_than_constant"],
        "q2_v27_new_external_confirmation": v27["status"] == "PASS_LRKZ_V27_NEW_EXTERNAL_CONTROLLER_CONFIRMATION" and
                                            v27["paired_model_replays"] == 6 and
                                            not v27["external_targets_used_for_selection"] and
                                            all(row["expanded_rho_beats_constant"] == 3 and
                                                row["expanded_pi_beats_constant"] == 3
                                                for row in v27["by_system"].values()),
        "q2_v28_end_to_end_development": v28["status"] == "PASS_LRKZ_V28_TWELVE_VALIDATION_ONLY_RUNS" and
                                         v28["jobs"] == 12 and not v28["test_evaluation_started"] and
                                         not v28["causal_attribution_claim_allowed"],
        "q2_v29_independent_transfer_result": v29["status"] == "PASS_LRKZ_V29_NEW_HOLDOUT_PAIRED_PHYSICS_PILOT" and
                                             v29["pairs"] == 12 and v29["settings"] == 4 and
                                             v29["v28_mse_mean_cell_wins"] == 1 and
                                             v29["v28_residual_mean_cell_wins"] == 0 and
                                             not v29["holdout_used_for_selection"] and
                                             not v29["causal_attribution_claim_allowed"],
        "q4_shuffled_correspondence_control": v31["status"] == "PASS_LRKZ_V31_FOUR_VARIANT_VECTOR_ARCHIVES" and
                                             v31["settings"] == 7 and
                                             v31["vector_archives"] == 21 and
                                             not v31["appendix_j_certified"],
        "q4_residual_first_audit": residual_focus["status"] == "PASS_RESIDUAL_FIRST_DESCRIPTIVE_AUDIT" and
                                   residual_focus["v24_verified_counts"]["random"]["mean_cell_wins"] == 5 and
                                   residual_focus["v24_verified_counts"]["uniform"]["mean_cell_wins"] == 4 and
                                   residual_focus["v31_cell_stats"][0]["mean_cell_wins"] == 5 and
                                   residual_focus["v31_cell_stats"][1]["mean_cell_wins"] == 4 and
                                   residual_focus["v31_cell_stats"][2]["mean_cell_wins"] == 5,
        "q4_full18_active_training": v32["status"] == "PASS_LRKZ_FULL18_V32_162_VALIDATION_ONLY_ACTIVE_CHECKPOINTS" and
                                     v32["jobs"] == 162 and v32["settings"] == 18 and
                                     v32["capacity_matched_within_each_setting_seed"] and
                                     v32["random_projector_rank_matched"] and
                                     v32["uniform_pi_uses_physical_projector"] and
                                     not v32["test_used_for_selection_or_training"],
        "q4_full18_new_holdout": v33_labels["status"] == "LRKZ_FULL18_V33_FRESH_REAL_SOLVER_LABELS_GENERATED_UNEVALUATED" and
                                 len(v33_labels["systems"]) == 3 and
                                 v33_labels["models_frozen_before_holdout_generation"] and
                                 all(row["count"] == 1000 and row["input_overlap_original"] == 0 and
                                     row["max_physical_label_residual"] < 1e-8 and
                                     all(prior["overlap"] == 0 for prior in row["prior_holdout_overlaps"].values())
                                     for row in v33_labels["systems"]),
        "q4_full18_vector_replay": v33["status"] == "PASS_LRKZ_FULL18_V33_162_FROZEN_MODELS_VECTOR_REPLAY" and
                                   v33["models"] == 162 and v33["settings"] == 18 and
                                   v33["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 11 and
                                   v33["comparisons"]["allocation_uniform"]["physical_residual_mean_cell_wins"] == 9 and
                                   v33["comparisons"]["projector_random"]["physical_residual_seed_wins"] == 23 and
                                   v33["comparisons"]["allocation_uniform"]["physical_residual_seed_wins"] == 26 and
                                   not v33["model_selection_used_holdout"],
        "q3_q4_full18_selected_unselected": v33_table["status"] == "LRKZ_FULL18_V33_COMPLETE_RESIDUAL_FIRST_DESCRIPTIVE_TABLE" and
                                          v33_table["settings"] == 18 and len(v33_table["cells"]) == 18 and
                                          v33_table["groups"]["legacy_h7_selected"]["cells"] == 7 and
                                          v33_table["groups"]["legacy_h7_unselected"]["cells"] == 11 and
                                          v33_table["groups"]["nonlinear_heat_fem"]["physical_residual_mean_cell_wins_vs_random"] == 5 and
                                          v33_table["groups"]["ieee118_acpf"]["physical_residual_mean_cell_wins_vs_random"] == 2 and
                                          v33_pipeline["status"] == "PASS_LRKZ_V32_TO_V33_COMPLETE_PIPELINE" and
                                          len(v33_pipeline["files"]) == 8,
        "q4_revised_ieee_rank4_targets": v34_targets["status"] == "PASS_LRKZ_V34_REVISED_GATE_IEEE_PHYSICAL_RANDOM_TARGETS" and
                                           v34_targets["center_count"] == 1024 and
                                           v34_targets["rank"] == 4 and
                                           v34_targets["random_pi_recomputed_from_physical_responses"] and
                                           v34_targets["revised_source_gate_pass"] and
                                           not v34_targets["original_appendix_j_certified"],
        "q4_revised_ieee_54_models": v34_training["status"] == "PASS_LRKZ_V34_54_ACTIVE_REVISED_GATE_IEEE_CHECKPOINTS" and
                                     v34_training["jobs"] == 54 and
                                     v34_training["capacity_matched_within_activation_seed"] and
                                     v34_training["all_controller_gradients_positive"] and
                                     not v34_training["test_used_for_training_or_selection"],
        "q4_revised_ieee_new_holdout": v35_labels["status"] == "LRKZ_V35_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED" and
                                       v35_labels["count"] == 1000 and
                                       v35_labels["input_overlap_original"] == 0 and
                                       v35_labels["max_physical_label_residual"] < 1e-8 and
                                       all(row["count"] == 0 for row in v35_labels["prior_holdout_overlaps"].values()),
        "q4_revised_ieee_vector_replay": v35["status"] == "PASS_LRKZ_V35_54_REVISED_GATE_IEEE_VECTOR_REPLAY" and
                                         v35["models"] == 54 and v35["activations"] == 6 and
                                         v35["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 2 and
                                         v35["comparisons"]["allocation_uniform"]["physical_residual_mean_cell_wins"] == 4 and
                                         v35["comparisons"]["projector_random"]["physical_residual_seed_wins"] == 6 and
                                         v35["comparisons"]["allocation_uniform"]["physical_residual_seed_wins"] == 9 and
                                         not v35["holdout_used_for_model_selection"] and
                                         v35_table["status"] == "LRKZ_V35_SIX_ACTIVATION_REVISED_GATE_IEEE_COMPLETE_TABLE" and
                                         len(v35_table["rows"]) == 6 and
                                         v35_pipeline["status"] == "PASS_LRKZ_V34_TO_V35_REVISED_IEEE_PIPELINE" and
                                         len(v35_pipeline["files"]) == 8,
        "q4_revised_ieee_train_mechanism": v34_mechanism["status"] == "PASS_LRKZ_V34_FROZEN_TRAIN_CENTER_MECHANISM_DIAGNOSTIC" and
                                           v34_mechanism["models"] == 54 and
                                           v34_mechanism["centers"] == 1024 and
                                           not v34_mechanism["external_holdout_or_test_used"] and
                                           v34_mechanism["by_variant"]["physics_true"]["pi_fit_ratio_mean"] < 1 and
                                           v34_mechanism["by_variant"]["physics_true"]["modulation_to_base_rms_mean"] < .01,
        "q4_ieee_scale_54_models": v36_training["status"] == "PASS_LRKZ_V36_54_ACTIVE_IEEE_SCALE_POINT_ONE_CHECKPOINTS" and
                                   v36_training["jobs"] == 54 and
                                   v36_training["capacity_matched_within_activation_seed"] and
                                   v36_training["all_controller_gradients_positive"] and
                                   not v36_training["test_used_for_training_or_selection"],
        "q4_ieee_scale_new_holdout": v37_labels["status"] == "LRKZ_V37_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED" and
                                      v37_labels["count"] == 1000 and
                                      v37_labels["input_overlap_original"] == 0 and
                                      v37_labels["max_physical_label_residual"] < 1e-8 and
                                      all(row["count"] == 0 for row in v37_labels["prior_holdout_overlaps"].values()),
        "q4_ieee_scale_vector_replay": v37["status"] == "PASS_LRKZ_V37_54_SCALE_POINT_ONE_IEEE_VECTOR_REPLAY" and
                                       v37["models"] == 54 and v37["activations"] == 6 and
                                       v37["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 2 and
                                       v37["comparisons"]["allocation_uniform"]["physical_residual_mean_cell_wins"] == 4 and
                                       v37["comparisons"]["projector_random"]["physical_residual_seed_wins"] == 8 and
                                       v37["comparisons"]["allocation_uniform"]["physical_residual_seed_wins"] == 10 and
                                       v37_table["status"] == "LRKZ_V37_SIX_ACTIVATION_IEEE_SCALE_POINT_ONE_COMPLETE_TABLE" and
                                       len(v37_table["rows"]) == 6 and
                                       v37_pipeline["status"] == "PASS_LRKZ_V36_TO_V37_IEEE_MODULATION_PIPELINE" and
                                       len(v37_pipeline["files"]) == 8 and
                                       not v37["holdout_used_for_model_selection"],
        "q4_ieee_scale_mechanism": v36_mechanism["status"] == "PASS_LRKZ_V36_FROZEN_TRAIN_CENTER_SCALE_MECHANISM_DIAGNOSTIC" and
                                    v36_mechanism["models"] == 54 and
                                    not v36_mechanism["external_holdout_or_test_used"] and
                                    9 < v36_mechanism["by_variant"]["physics_true"]["v36_over_v34_modulation_ratio_mean"] < 11,
        "q4_frozen_ieee_descriptor_correspondence": v38_labels["status"] == "LRKZ_V38_NEW_IEEE_FROZEN_INTERVENTION_LABELS_UNEVALUATED" and
                                                v38_labels["count"] == 1000 and
                                                v38_labels["input_overlap_original"] == 0 and
                                                all(row["count"] == 0 for row in v38_labels["prior_holdout_overlaps"].values()) and
                                                v38_evaluation["status"] == "LRKZ_V38_FROZEN_IEEE_DESCRIPTOR_INTERVENTIONS_EVALUATED" and
                                                v38_evaluation["models"] == 18 and
                                                v38_evaluation["model_weights_and_projector_fixed"] and
                                                v38_evaluation["beta_natural_in_all_modes"] and
                                                not v38_evaluation["holdout_used_for_selection"] and
                                                v38["status"] == "PASS_LRKZ_V38_18_FROZEN_MODELS_FOUR_MODE_VECTOR_REPLAY" and
                                                v38["models"] == 18 and
                                                all(row["natural_residual_seed_wins"] == 18 and
                                                    row["natural_mse_seed_wins"] == 18 and
                                                    row["natural_residual_mean_cell_wins"] == 6
                                                    for row in v38["comparisons"].values()) and
                                                v38_table["status"] == "LRKZ_V38_COMPLETE_FROZEN_DESCRIPTOR_INTERVENTION_TABLE" and
                                                len(v38_table["rows"]) == 6,
        "q4_matched_arm_allocation_correspondence": v39_labels["status"] == "LRKZ_V39_NEW_IEEE_MATCHED_SHUFFLE_LABELS_UNEVALUATED" and
                                                    v39_labels["count"] == 1000 and
                                                    v39_labels["input_overlap_original"] == 0 and
                                                    all(row["count"] == 0 for row in v39_labels["prior_holdout_overlaps"].values()) and
                                                    v39_evaluation["status"] == "LRKZ_V39_MATCHED_ARM_DESCRIPTOR_SHUFFLE_EVALUATED" and
                                                    v39_evaluation["models"] == 54 and
                                                    v39_evaluation["model_weights_and_projector_fixed_within_each_arm"] and
                                                    v39_evaluation["beta_natural_in_all_modes"] and
                                                    not v39_evaluation["holdout_used_for_selection"] and
                                                    v39["status"] == "PASS_LRKZ_V39_54_MATCHED_ARM_SHUFFLE_VECTOR_REPLAY" and
                                                    v39["models"] == 54 and
                                                    v39["interactions"]["pi_shuffled_vs_projector_random"]["physical_penalty_mean_cell_wins"] == 6 and
                                                    v39["interactions"]["pi_shuffled_vs_projector_random"]["physical_penalty_seed_wins"] == 14 and
                                                    v39["interactions"]["pi_shuffled_vs_allocation_uniform"]["physical_penalty_seed_wins"] == 18 and
                                                    v39["interactions"]["rho_pi_shuffled_vs_projector_random"]["physical_penalty_mean_cell_wins"] == 1 and
                                                    v39_table["status"] == "LRKZ_V39_COMPLETE_MATCHED_ARM_CORRESPONDENCE_TABLE" and
                                                    len(v39_table["rows"]) == 6,
        "q4_matched_arm_swap_magnitude_boundary": v39_magnitude["status"] == "LRKZ_V39_POSTHOC_SWAP_MAGNITUDE_AUDIT" and
                                                   v39_magnitude["models"] == 54 and
                                                   v39_magnitude["posthoc_not_preregistered"] and
                                                   v39_magnitude["by_variant"]["physics_true"]["pi_swap_rms_mean"] >
                                                   v39_magnitude["by_variant"]["projector_random"]["pi_swap_rms_mean"] and
                                                   v39_magnitude["per_unit_interactions"]["projector_random"]["physical_per_unit_seed_wins"] == 8 and
                                                   v39_magnitude["per_unit_interactions"]["projector_random"]["physical_per_unit_mean_cell_wins"] == 2,
        "q4_quantile_random_control": v40_targets["status"] == "PASS_LRKZ_V40_TRAIN_ONLY_QUANTILE_RANDOM_TARGETS" and
                                      v40_targets["physical_marginal_exactly_matched"] and
                                      v40_training["status"] == "PASS_LRKZ_V40_18_QUANTILE_RANDOM_ACTIVE_CHECKPOINTS" and
                                      v40_training["models"] == 18 and
                                      v41_labels["status"] == "LRKZ_V41_NEW_IEEE_QUANTILE_CONTROL_LABELS_UNEVALUATED" and
                                      v41_labels["input_overlap_original"] == 0 and
                                      all(row["count"] == 0 for row in v41_labels["prior_holdout_overlaps"].values()) and
                                      v41["status"] == "PASS_LRKZ_V41_72_FOUR_ARM_IEEE_VECTOR_REPLAY" and
                                      v41["models"] == 72 and
                                      v41["comparisons"]["random_quantile_matched"]["physical_residual_mean_cell_wins"] == 2 and
                                      v41["comparisons"]["random_quantile_matched"]["physical_residual_seed_wins"] == 8 and
                                      v41_table["status"] == "LRKZ_V41_COMPLETE_FOUR_ARM_DISTRIBUTION_MATCHED_TABLE" and
                                      len(v41_table["rows"]) == 6 and
                                      v41_pipeline["status"] == "PASS_LRKZ_V40_TO_V41_QUANTILE_CONTROL_PIPELINE" and
                                      len(v41_pipeline["files"]) == 8,
        "q2_v42_descriptor_generalization_gap": v40_fit["status"] == "LRKZ_V40_POSTHOC_TRAIN_CENTER_PI_FIT_AUDIT" and
                                                   v40_fit["models"] == 36 and
                                                   v40_fit["posthoc_not_preregistered"] and
                                                   v42_targets["status"] == "PASS_LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_PROBE" and
                                                   v42_targets["centers"] == 256 and
                                                   v42_targets["target_center_overlap"] == 0 and
                                                   v42_targets["physical_response_spots"] == 24 and
                                                   v42["status"] == "PASS_LRKZ_V42_54_DISJOINT_GEOMETRY_CONTROLLER_REPLAY" and
                                                   v42["models"] == 54 and
                                                   v42["comparisons"]["random_quantile_matched"]["physical_fit_seed_wins"] == 3 and
                                                   v42_eval["by_variant"]["physics_true"]["pi_rmse_over_constant_mean"] > 1 and
                                                   v42_noise["status"] == "LRKZ_V42_PROBE_NOISE_VERSUS_CONTROLLER_ERROR_AUDIT" and
                                                   v42_noise["physical_model_error_over_split_noise"] > 8 and
                                                   v42_noise["rows"][0]["S_pi"] > 10,
        "q2_v43_v45_expanded_controller_confirmation":
            v43_targets["status"] == "PASS_LRKZ_V43_EXPANDED_TRAIN_ONLY_GEOMETRY_TARGETS" and
            v43_targets["new_train_centers"] == 2048 and
            v43_targets["geometry_validation_centers"] == 256 and
            v43_targets["response_spots"] == 40 and
            v43_v44["status"] == "PASS_LRKZ_V43_V44_18_CONTROLLER_GEOMETRY_VALIDATION_REPLAYS" and
            v43_v44["models"] == 18 and not v43_v44["external_test_used"] and
            v43_predictability["status"] == "LRKZ_V43_FIXED_MODEL_PI_PREDICTABILITY_DIAGNOSTIC" and
            len(v43_predictability["rows"]) == 16 and
            v45_targets["status"] == "PASS_LRKZ_V45_FRESH_TRAIN_SPLIT_GEOMETRY_TARGETS" and
            v45_targets["centers"] == 256 and
            v45_targets["physical_response_spots"] == 24 and
            v45["status"] == "PASS_LRKZ_V45_27_FROZEN_CONTROLLER_EXTERNAL_GEOMETRY_REPLAYS" and
            v45["models"] == 27 and
            v45["expanded_pi_only_beats_original_physical_seed_pairs"] == 3 and
            v45["by_cohort_physical_pi_rmse_over_constant"]["expanded_pi_only"] > 1 and
            v45_eval["geometry_targets_used_for_training_or_selection"] is False,
        "q2_v46_v47_large_budget_confirmation":
            v46_targets["status"] == "PASS_LRKZ_V46_11264_TRAIN_ONLY_GEOMETRY_BUDGET" and
            v46_targets["new_train_centers"] == 8192 and
            v46_targets["combined_train_targets"] == 11264 and
            v46_targets["physical_response_spots"] == 40 and
            v46_controller["status"] ==
            "PASS_LRKZ_V46_NINE_PI_ONLY_CONTROLLER_GEOMETRY_VALIDATION_REPLAYS" and
            v46_controller["models"] == 9 and
            v46_controller["physical_pi_better_than_constant_seeds"] == 3 and
            v47_targets["status"] == "PASS_LRKZ_V47_EXTERNAL_GEOMETRY_TARGETS" and
            v47_targets["centers"] == 256 and
            v47_targets["physical_response_spots"] == 24 and
            v47["status"] ==
            "PASS_LRKZ_V47_27_FROZEN_CONTROLLER_EXTERNAL_GEOMETRY_REPLAYS" and
            v47["models"] == 27 and
            v47["large_physical_better_than_constant_seed_pairs"] == 0 and
            v47["large_physical_better_than_old_seed_pairs"] == 3 and
            v47["physical_pi_rmse_over_constant_by_cohort"]["large_11264_pi_only"] > 1 and
            not v47_eval["geometry_targets_used_for_training_or_selection"],
        "q2_v48_v49_neural_feature_confirmation":
            v48["status"] == "PASS_LRKZ_V48_EIGHT_FIXED_PI_FEATURE_REPLAYS" and
            v48["models"] == 8 and
            0.96 < v48["deployable_frozen_prediction_ridge_ratio"] < 0.98 and
            v49_targets["status"] == "PASS_LRKZ_V49_FRESH_NEURAL_FEATURE_GEOMETRY_TARGETS" and
            v49_targets["centers"] == 256 and
            v49_targets["physical_response_spots"] == 24 and
            v49["status"] == "PASS_LRKZ_V49_FROZEN_NEURAL_FEATURE_FOUR_RIDGE_REPLAYS" and
            v49["projectors"] == 4 and
            0.99 < v49["physical_rmse_over_constant"] < 1 and
            not v49["true_physical_state_access_at_inference"] and
            not v49["solver_or_JVP_access_at_inference"],
        "q2_v50_revised_kuramoto_heat_numeric_gates":
            v50["status"] == "PASS_LRKZ_V50_TWO_SYSTEM_REVISED_GATE_BANK_REPLAYS" and
            v50["center_count_per_system"] == 512 and
            v50["systems"]["kuramoto64"]["rank"] == 1 and
            v50["systems"]["nonlinear_heat_fem"]["rank"] == 3 and
            all(row["all_numeric_pass"] and row["physical_response_spots"] == 12 and
                not row["max_spot_abs_error"] for row in v50["systems"].values()) and
            not v50["original_appendix_j_certified"],
        "q4_v51_v52_heat_revised_gate_active_attribution":
            v51_targets["status"] == "PASS_LRKZ_V51_HEAT_MATCHED_PASSED_GATE_TARGETS" and
            v51_training["status"] == "PASS_LRKZ_V51_54_ACTIVE_HEAT_RANK3_CHECKPOINTS" and
            v51_training["jobs"] == 54 and
            v52_labels["status"] == "LRKZ_V52_NEW_HEAT_REAL_SOLVER_LABELS_UNEVALUATED" and
            v52_labels["count"] == 1000 and
            v52_labels["input_overlap_original"] == 0 and
            v52["status"] == "PASS_LRKZ_V52_HEAT_RANK3_54_CHECKPOINT_VECTOR_REPLAY" and
            v52["models"] == 54 and v52["settings"] == 6 and
            v52["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 5 and
            v52["comparisons"]["allocation_uniform"]["physical_residual_mean_cell_wins"] == 6 and
            v52["comparisons"]["projector_random"]["physical_residual_seed_wins"] == 12 and
            v52["comparisons"]["allocation_uniform"]["physical_residual_seed_wins"] == 12 and
            v52_table["status"] == "LRKZ_V52_COMPLETE_HEAT_RANK3_TABLE" and
            len(v52_table["rows"]) == 54 and
            not v52["original_appendix_j_certified"],
        "q4_v53_v54_kuramoto_revised_gate_full_negative_matrix":
            v53_targets["status"] == "PASS_LRKZ_V53_KURAMOTO_MATCHED_PASSED_GATE_TARGETS" and
            v53_targets["physical_response_spots"] == 24 and
            v53_training["status"] == "PASS_LRKZ_V53_54_ACTIVE_KURAMOTO_RANK1_CHECKPOINTS" and
            v53_training["jobs"] == 54 and
            v53_mechanism["status"] == "LRKZ_V53_KURAMOTO_FROZEN_TRAIN_CENTER_MECHANISM_AUDIT" and
            v53_mechanism["models"] == 54 and
            v53_mechanism["by_variant"]["physics_true"]["best_epoch_lt_50"] == 13 and
            v54_correction["status"] == "V54_PRE_EVALUATION_SAMPLER_CORRECTION" and
            v54_correction["invalid_attempt_bad_physical_labels"] == 1000 and
            not v54_correction["model_evaluation_started"] and
            v54_labels["status"] == "LRKZ_V54_NEW_KURAMOTO_REAL_SOLVER_LABELS_UNEVALUATED" and
            v54_labels["count"] == 1000 and
            v54_labels["max_physical_label_residual"] == 0 and
            v54["status"] == "PASS_LRKZ_V54_KURAMOTO_RANK1_54_CHECKPOINT_VECTOR_REPLAY" and
            v54["models"] == 54 and v54["settings"] == 6 and
            v54["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 2 and
            v54["comparisons"]["allocation_uniform"]["physical_residual_mean_cell_wins"] == 1 and
            v54_table["status"] == "LRKZ_V54_COMPLETE_KURAMOTO_RANK1_TABLE" and
            len(v54_table["rows"]) == 54 and
            not v54["original_appendix_j_certified"],
        "q4_v55_v56_kuramoto_stronger_full_matrix":
            v55_training["status"] == "PASS_LRKZ_V55_54_STRONGER_ACTIVE_KURAMOTO_CHECKPOINTS" and
            v55_training["jobs"] == 54 and
            v55_training["capacity_matched_within_activation_seed"] and
            v55_mechanism["status"] == "LRKZ_V55_KURAMOTO_FROZEN_TRAIN_CENTER_MECHANISM_AUDIT" and
            v55_mechanism["models"] == 54 and
            v55_mechanism["by_variant"]["physics_true"]["pi_fit_ratio_mean"] < .6 and
            v55_mechanism["by_variant"]["projector_random"]["best_epoch_lt_50"] == 18 and
            v56_labels["status"] == "LRKZ_V56_NEW_KURAMOTO_REAL_PHYSICS_LABELS_UNEVALUATED" and
            v56_labels["count"] == 1000 and
            v56_labels["max_physical_label_residual"] == 0 and
            all(row["count"] == 0 for row in v56_labels["prior_holdout_overlaps"].values()) and
            v56["status"] == "PASS_LRKZ_V56_KURAMOTO_STRONGER_54_CHECKPOINT_VECTOR_REPLAY" and
            v56["models"] == 54 and v56["settings"] == 6 and
            v56["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 6 and
            v56["comparisons"]["projector_random"]["physical_residual_seed_wins"] == 18 and
            v56["comparisons"]["projector_random"]["physical_mse_seed_wins"] == 18 and
            v56["comparisons"]["allocation_uniform"]["physical_residual_mean_cell_wins"] == 3 and
            v56["comparisons"]["allocation_uniform"]["physical_mse_mean_cell_wins"] == 0 and
            v56_table["status"] == "LRKZ_V56_COMPLETE_KURAMOTO_STRONGER_TABLE" and
            len(v56_table["rows"]) == 54 and
            not v56["original_appendix_j_certified"],
        "q4_v57_v58_ieee_stronger_mixed_matrix":
            v57_launch["status"] == "LRKZ_V57_IEEE_STRONGER_MATRIX_PROCESSES_COMPLETE" and
            v57_launch["expected_jobs"] == 54 and v57_launch["passed_processes"] == 54 and
            v57_launch["failed_processes"] == 0 and not v57_launch["test_used_for_selection"] and
            v58_labels["status"] == "LRKZ_V58_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED" and
            v58_labels["count"] == 1000 and v58_labels["input_overlap_original"] == 0 and
            all(row["count"] == 0 for row in v58_labels["prior_holdout_overlaps"].values()) and
            v58["status"] == "PASS_LRKZ_V58_IEEE_STRONGER_54_CHECKPOINT_VECTOR_REPLAY" and
            v58["models"] == 54 and v58["settings"] == 6 and
            v58["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 1 and
            v58["comparisons"]["allocation_uniform"]["physical_residual_mean_cell_wins"] == 2 and
            v58_table["status"] == "LRKZ_V58_COMPLETE_IEEE_STRONGER_TABLE" and
            len(v58_table["rows"]) == 54 and not v58["original_appendix_j_certified"],
        "q4_v60_kuramoto_fixed_epoch_orientation_replay":
            v60["status"] == "PASS_LRKZ_V60_FIXED_EPOCH_54_CHECKPOINT_VECTOR_REPLAY" and
            v60["models"] == 54 and v60["settings"] == 6 and
            v60_labels["status"] == "LRKZ_V60_NEW_FIXED_EPOCH_KURAMOTO_LABELS_UNEVALUATED" and
            v60_labels["count"] == 1000 and v60_labels["max_physical_label_residual"] == 0 and
            v60["comparisons"]["projector_random"]["physical_residual_seed_wins"] == 16 and
            v60["comparisons"]["projector_random"]["physical_mse_seed_wins"] == 18 and
            v60["comparisons"]["projector_random"]["physical_residual_mean_cell_wins"] == 6 and
            v60["comparisons"]["allocation_uniform"]["physical_residual_seed_wins"] == 5 and
            v60["comparisons"]["allocation_uniform"]["physical_mse_seed_wins"] == 0 and
            not v60["original_appendix_j_certified"],
        "q4_v63_v64_additional_nonphysical_controls":
            v63_training["status"] == "PASS_LRKZ_V63_42_NONPHYSICAL_ACTIVE_CHECKPOINTS" and
            v63_training["models"] == 42 and v63_training["settings"] == 7 and
            v63_training["capacity_matched_to_physical_arm"] and
            v63_training["pseudo_targets_input_only"] and
            v63_training["uniform_targets_constant"] and
            v63_training["no_physical_projector_or_local_targets"] and
            v64_labels["status"] == "LRKZ_V64_NEW_FIVE_ARM_REAL_SOLVER_LABELS_UNEVALUATED" and
            len(v64_labels["systems"]) == 3 and
            all(row["count"] == 1000 and row["input_overlap_original"] == 0 and
                all(prior["count"] == 0 for prior in row["prior_holdout_overlaps"].values())
                for row in v64_labels["systems"]) and
            v64["status"] == "PASS_LRKZ_V64_FIVE_ARM_105_CHECKPOINT_VECTOR_REPLAY" and
            v64["models"] == 105 and v64["settings"] == 7 and
            v64["same_new_holdout_for_all_arms"] and
            v64["reviewer_specified_controls_retained"] and
            v64["comparisons"]["random_input_conditioning"]["physical_residual_mean_setting_wins"] == 5 and
            v64["comparisons"]["random_uniform_no_physics"]["physical_residual_mean_setting_wins"] == 4 and
            v64_table["status"] == "LRKZ_V64_COMPLETE_FIVE_ARM_NONPHYSICAL_CONTROL_TABLE" and
            v64_table["models"] == 105 and v64_table["settings"] == 7 and
            v64_table["source_hashes"]["verification"] ==
                manifest["files"]["q4_v64_five_arm_verification"]["sha256"] and
            v64_addendum["status"] == "PASS_LRKZ_V64_NONPHYSICAL_ADDENDUM_SEVEN_ROW_REPLAY" and
            v64_addendum["numeric_values_checked"] == 35 and
            v64_addendum["reviewer_controls_not_replaced"] and
            v64_addendum["source_hashes"]["table"] ==
                manifest["files"]["q4_v64_five_arm_table_json"]["sha256"],
        "q4_v65_v66_equal_search_complete_confirmation":
            v65_training["status"] == "PASS_LRKZ_V65_140_EQUAL_BUDGET_SEARCH_CHECKPOINTS" and
            v65_training["all_trained_checkpoints"] == 140 and
            v65_training["selected_models"] == 105 and
            v65_training["candidate_grid_equal_for_every_arm"] and
            v65_training["all_candidates_completed_400_epochs"] and
            not v65_training["test_or_holdout_used_for_selection"] and
            v65_selection["status"] == "LRKZ_V65_VALIDATION_ONLY_CANDIDATES_SELECTED" and
            v65_selection["arms"] == 35 and
            v66_labels["status"] == "LRKZ_V66_FRESH_REAL_SOLVER_LABELS_UNEVALUATED" and
            len(v66_labels["systems"]) == 3 and
            all(row["count"] == 1000 and row["input_overlap_original"] == 0 and
                all(prior["count"] == 0 for prior in row["prior_holdout_overlaps"].values())
                for row in v66_labels["systems"]) and
            v66["status"] == "PASS_LRKZ_V66_105_SELECTED_CHECKPOINT_VECTOR_REPLAY" and
            v66["models"] == 105 and v66["settings"] == 7 and
            v66["equal_search_budget_verified"] and
            v66["new_holdout_after_model_freeze"] and
            v66["all_five_arms_same_physical_inputs"] and
            v66["comparisons"]["projector_random"]["physical_residual_setting_wins"] == 4 and
            v66["comparisons"]["allocation_uniform"]["physical_mse_setting_wins"] == 1 and
            v66["comparisons"]["random_input_conditioning"]["physical_residual_setting_wins"] == 3 and
            v66["comparisons"]["random_uniform_no_physics"]["physical_residual_setting_wins"] == 5 and
            v66_table["status"] == "LRKZ_V66_COMPLETE_EQUAL_SEARCH_FIVE_ARM_TABLE" and
            v66_table["models"] == 105 and v66_table["settings"] == 7 and
            v66_table["source_hashes"]["verification"] ==
                manifest["files"]["q4_v66_verification"]["sha256"],
        "lrkz_manuscript_v12_author_review":
            v12_manifest["status"] == "LRKZ_V12_AUTHOR_REVIEW_MANUSCRIPT_WITH_V50_V60" and
            not v12_manifest["submitted_or_published"] and
            v12_manifest["evidence_audit"] == "audits/lrkz_final_requirement_audit.json",
        "lrkz_submission_response_v60_traceability":
            response_v60["status"] == "PASS_LRKZ_SUBMISSION_READY_V60_Q1_Q4_TRACEABILITY" and
            response_v60["sections"] == ["Q1", "Q2", "Q3", "Q4"] and
            len(response_v60["evidence"]) == 3 and
            response_v60["author_review_only"] and
            all(token in traceability_text for token in ["Q1 / W1", "Q2 / W2", "Q3 / W2", "Q4 / W2", "Gate scope"]) and
            response_pdf.is_file() and response_pdf.stat().st_size > 10000,
        "lrkz_v62_evidence_first_complete_matrix":
            response_v62["status"] == "PASS_LRKZ_V62_EVIDENCE_FIRST_COMPLETE_REPLAY" and
            response_v62["systems"] == 3 and response_v62["models_per_system"] == 54 and
            response_v62["response_bytes"] <= 5000 and
            response_v62["all_cells_retained"] and
            not response_v62["original_appendix_j_certified"] and
            response_v62["source_hashes"]["synthesis"] ==
                manifest["files"]["lrkz_v62_synthesis_json"]["sha256"] and
            response_v62["source_hashes"]["response"] ==
                manifest["files"]["lrkz_v62_concise_response"]["sha256"],
        "lrkz_iclr2027_submission_response_5000":
            response_5000["status"] == "PASS_LRKZ_ICLR2027_RESPONSE_UNDER_5000" and
            4500 <= response_5000["characters"] <= 5000 and
            response_5000["starts_and_ends_with_thanks"] and
            response_5000["uses_second_person_without_the_reviewer"] and
            response_5000["anonymous"] and response_5000["q1_q4_covered"] and
            response_5000["result_tables"] == 4 and
            response_5000["q1_numeric_rows_replayed"] == 2 and
            response_5000["gate_rows_replayed"] == 3 and
            response_5000["q3_rows_replayed"] == 3 and
            response_5000["q4_numeric_rows_replayed"] == 7 and
            response_5000["source_hashes"]["response"] ==
                manifest["files"]["lrkz_iclr2027_submission_response_5000"]["sha256"],
        "lrkz_gate_reconciliation_v61":
            all(token in gate_reconciliation_text for token in
                ["0.72436", "0.75635", "0.60449", "E_proj<=0.25",
                 "Q_sub>=0.90", "S_pi>=2", "cannot certify the submitted"]),
        "lrkz_manuscript_v11_author_review": v11_manifest["status"] == "LRKZ_V11_AUTHOR_REVIEW_MANIFEST_NOT_SUBMITTED" and
                                             v11_manifest["official_pdf_sha256"] == manifest["files"]["submitted_pdf"]["sha256"] and
                                             v11_manifest["unchanged_inherited_source_count"] == 33 and
                                             not v11_manifest["submitted_or_published"] and
                                             v11_qa["status"] == "PASS_LRKZ_V11_COMPILE_SOURCE_AND_VISUAL_QA_AUTHOR_REVIEW_ONLY" and
                                             v11_qa["draft_pdf_pages"] == 46 and
                                             v11_qa["source_tables_hashes_verified"] and
                                             v11_qa["unrelated_inherited_source_unchanged"] and
                                             v11_qa["visual_pages_reviewed"] == [9, 38, 39, 40, 41, 45, 46] and
                                             not v11_qa["overfull_or_undefined_reference_warnings"] and
                                             not v11_qa["submitted_or_published"],
        "manifest": manifest["status"] == "LRKZ_ARTIFACT_MANIFEST_AUTHOR_REVIEW_ONLY" and
                    not manifest["missing"] and not manifest["submission_or_publication"],
    }
    if not all(checks.values()):
        raise ValueError(f"LrKz final audit failed: {checks}")
    result = {
        "status": "PASS_LRKZ_REQUIREMENT_AUDIT_WITH_UNCERTIFIED_GATE",
        "checks": checks,
        "global_completion": "INCOMPLETE_PAPER_FAITHFUL_VALIDATION",
        "gate_status": "APPENDIX_J_NOT_CERTIFIED",
        "v64_claim_boundary": "Additional no-local-physics controls C/N are same-capacity rank-matched active GANR arms but are not replacements for reviewer-specified recomputed-random R and fixed-DRS-uniform U. All 105 same-holdout model vectors verify. Physical residual wins 5/7 setting means versus C and 4/7 versus N; IEEE and MSE remain mixed.",
        "v66_claim_boundary": "Equal A/B validation search and 400-epoch candidate budgets for all five arms, with 105 selected models evaluated on 1,000 fresh physical inputs per system after model freeze. P residual setting wins are 4/7 versus R, 4/7 versus U, 3/7 versus C, and 5/7 versus N. P is not universally superior on either endpoint. All adverse outcomes remain visible; original Appendix J is not certified.",
        "claim_boundary": "Q1 Heat correction and legacy 17/18 mean-cell, 49/54 seed residual wins; Q2 Eq96 access, independently passed V50 revised Kuramoto rank-1 and Heat rank-3 numeric gates, and original Appendix J failure; Q3 outcome-enriched H7 selection plus complete 18-setting revised coverage; Q4 active physical/random/uniform controls with fresh holdouts and vector replay. V33 physical residual wins 11/18 versus random and 9/18 versus uniform. V51/V52 revised Heat rank-3 physical residual wins 5/6 activation means and 12/18 seeds versus random, 6/6 means and 12/18 seeds versus uniform; GELU favors random. V53/V54 revised Kuramoto rank-1 initial physical residual wins only 2/6 versus random and 1/6 versus uniform after a documented sampler correction. V55/V56 stronger validation-selected training gives 6/6 activation and 18/18 seed residual and MSE wins versus random, but only 3/6 residual and 0/6 MSE wins versus uniform. V60 fixed-final-epoch retraining removes early-stop selection: physical beats random in residual 16/18 seeds and MSE 18/18, while uniform remains mixed. V57/V58 applies the stronger budget to IEEE with late convergence in all arms, yet physical residual wins only 1/6 activation means versus random and 2/6 versus uniform; MSE wins 2/6 versus each. IEEE V34/V35 and distribution-matched V40/V41 remain mixed or unfavorable. V39 matched-arm pi shuffle gives a larger physical penalty in 6/6 activation means and 14/18 seeds versus random, but physical pi perturbations are larger and per-unit sensitivity is not superior. V42/V45/V47 reveal an IEEE descriptor-head generalization gap; V49 frozen-neural-state Ridge improves pi recovery by only 0.19 percent relative to constant on a new center bank. The 47-page v12 author-review manuscript includes V50-V60 and remains author-review only. Submitted Appendix J remains uncertified; no universal causal or certified submitted Full GA-NAR claim is supported.",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
