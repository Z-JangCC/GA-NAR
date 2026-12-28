"""Versioned cross-protocol E06 table with explicit backbone and budget labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rebuttal.run_e06_joint_operator import ROOT, sha


COHORTS = (
    ("frozen_plugin_full_labels", "audits/gypj_e06_same_backbone_summary_v1.json",
     "outputs/result_tables/gypj_e06_same_backbone_summary_v1.csv"),
    ("joint_full_labels", "audits/gypj_e06_joint_same_backbone_summary_v1.json",
     "outputs/result_tables/gypj_e06_joint_same_backbone_summary_v1.csv"),
)
LOW_LABEL = (
    ("joint_2000_labels_200_epochs", "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_EVAL_V1/summary.json",
     "audits/gypj_e06_ieee_lowlabel_v1_holdout_verification.json"),
    ("joint_2000_labels_step_matched", "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_EVAL_V2/summary.json",
     "audits/gypj_e06_ieee_lowlabel_v2_holdout_verification.json"),
    ("joint_2000_labels_centers_included", "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_EVAL_V3/summary.json",
     "audits/gypj_e06_ieee_lowlabel_v3_holdout_verification.json"),
)
CAPACITY_V4 = ("joint_2000_labels_no_aux_capacity_controls",
               "rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_EVAL_V4/summary.json",
               "audits/gypj_e06_ieee_capacity_v4_holdout_verification.json")
ACTIVATION_V5 = ("joint_2000_labels_activation_sweep",
                 "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_EVAL_V5/summary.json",
                 "audits/gypj_e06_ieee_activation_v5_holdout_verification.json")
SCALE_V6 = ("joint_2000_labels_softplus_scale_sensitivity",
            "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_EVAL_V6/summary.json",
            "audits/gypj_e06_ieee_softplus_v6_holdout_verification.json")
GRID_V7 = ("joint_2000_labels_softplus_scale_grid",
           "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_GRID_EVAL_V7/summary.json",
           "audits/gypj_e06_ieee_softplus_grid_v7_holdout_verification.json")
FILM_V8 = ("joint_2000_labels_softplus_film_control",
           "rebuttal_runs/E06_GYPJ_IEEE_FILM_EVAL_V8/summary.json",
           "audits/gypj_e06_ieee_film_v8_holdout_verification.json")
RESIDUAL_V9 = ("joint_2000_labels_softplus_residual_control",
               "rebuttal_runs/E06_GYPJ_IEEE_RESIDUAL_EVAL_V9/summary.json",
               "audits/gypj_e06_ieee_residual_v9_holdout_verification.json")
ALIGNED_RANDOM_V14 = ("joint_2000_labels_aligned_random_geometry",
                      "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_EVAL_V14/summary.json",
                      "audits/gypj_e06_ieee_aligned_random_v14_holdout_verification.json")
RHO_ONLY_V15 = ("joint_2000_labels_rho_only_geometry",
                "rebuttal_runs/E06_GYPJ_IEEE_RHO_ONLY_EVAL_V15/summary.json",
                "audits/gypj_e06_ieee_rho_only_v15_holdout_verification.json")
FACTORIAL_V16 = ("joint_2000_labels_projector_target_factorial_diagnostic",
                 "rebuttal_runs/E06_GYPJ_IEEE_PROJECTOR_TARGET_EVAL_V16/summary.json",
                 "audits/gypj_e06_ieee_projector_target_v16_holdout_verification.json")
SCALE_V17 = ("joint_2000_labels_equal_budget_validation_scale_scan",
             "rebuttal_runs/E06_GYPJ_IEEE_SCALE_EVAL_V17/summary.json",
             "audits/gypj_e06_ieee_scale_v17_holdout_verification.json")
CORRECTED_V18 = ("joint_2000_labels_rank10_dimension_corrected_geometry",
                 "rebuttal_runs/E06_GYPJ_IEEE_DIMENSION_CORRECTED_EVAL_V18/summary.json",
                 "audits/gypj_e06_ieee_dimension_corrected_v18_holdout_verification.json")
EXACT_RANK5_V19_V20 = (
    ("joint_2000_labels_rank5_exact_trace_revised_v19",
     "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK5_EVAL_V19/summary.json",
     "audits/gypj_e06_ieee_exact_rank5_v19_holdout_verification.json",
     "GYPJ_IEEE_EXACT_RANK5_V19_HOLDOUT_EVALUATED_REVISED_METHOD",
     "PASS_GYPJ_IEEE_EXACT_RANK5_V19_HOLDOUT_REPLAY_REVISED_METHOD", 101376),
    ("frozen_rank5_exact_trace_second_holdout_v20",
     "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK5_CONFIRM_EVAL_V20/summary.json",
     "audits/gypj_e06_ieee_exact_rank5_v20_holdout_verification.json",
     "GYPJ_IEEE_EXACT_RANK5_V20_FROZEN_CONFIRMATION_EVALUATED",
     "PASS_GYPJ_IEEE_EXACT_RANK5_V20_FROZEN_HOLDOUT_REPLAY", 0),
)
EXACT_RANK10_V21 = (
    "joint_2000_labels_rank10_exact_trace_90pct_diagnostic_v21",
    "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK10_EVAL_V21/summary.json",
    "audits/gypj_e06_ieee_exact_rank10_v21_holdout_verification.json",
)
STABLE_RANK4_V25_V26 = (
    ("joint_2000_labels_stable_rank4_exact_trace_revised_v25",
     "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_EVAL_V25/summary.json",
     "audits/gypj_stable_rank4_v25_holdout_verification.json",
     "GYPJ_STABLE_RANK4_V25_HOLDOUT_EVALUATED_EXPLORATORY",
     "PASS_GYPJ_STABLE_RANK4_V25_HOLDOUT_REPLAY_EXPLORATORY", 101376),
    ("frozen_stable_rank4_exact_trace_second_holdout_v26",
     "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_CONFIRM_EVAL_V26/summary.json",
     "audits/gypj_stable_rank4_v26_holdout_verification.json",
     "GYPJ_STABLE_RANK4_V26_FROZEN_CONFIRMATION_EVALUATED",
     "PASS_GYPJ_STABLE_RANK4_V26_FROZEN_HOLDOUT_REPLAY", 0),
)
HEAT_ALIGNED_V27 = (
    "heat_fno_joint_full_labels_aligned_random_bank_series_v27",
    "rebuttal_runs/E06_GYPJ_HEAT_ALIGNED_EVAL_V27/summary.json",
    "audits/gypj_heat_aligned_v27_holdout_verification.json",
)
HEAT_SCALE_V28 = (
    "heat_fno_frozen_equal_grid_validation_scale_bank_series_v28",
    "rebuttal_runs/E06_GYPJ_HEAT_SCALE_EVAL_V28/summary.json",
    "audits/gypj_heat_scale_v28_holdout_verification.json",
)
KURAMOTO_ALIGNED_V29 = (
    "kuramoto_deeponet_joint_full_labels_aligned_random_bank_series_v29",
    "rebuttal_runs/E06_GYPJ_KURAMOTO_ALIGNED_EVAL_V29/summary.json",
    "audits/gypj_kuramoto_aligned_v29_holdout_verification.json",
)
KURAMOTO_FROZEN_V31 = (
    "kuramoto_deeponet_frozen_strong_backbone_aligned_random_bank_series_v31",
    "rebuttal_runs/E06_GYPJ_KURAMOTO_FROZEN_EVAL_V31/summary.json",
    "audits/gypj_kuramoto_frozen_v31_holdout_verification.json",
)
RANK10_SCALE_V32 = (
    "ieee_frozen_rank10_exact_trace_equal_validation_scale_v32",
    "rebuttal_runs/E06_GYPJ_IEEE_RANK10_EXACT_SCALE_EVAL_V32/summary.json",
    "audits/gypj_ieee_rank10_exact_scale_v32_holdout_verification.json",
)


def build(output: Path, table: Path):
    rows = []
    sources = {}
    with np.load(ROOT / "configs/gypj_e06_ieee_lowlabel_indices_v1.npz", allow_pickle=False) as values:
        random_subset = values["train_indices"]
    with np.load(ROOT / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz",
                 allow_pickle=False) as values:
        center_indices = values["center_indices"]
    random_center_overlap = int(np.isin(center_indices, random_subset).sum())
    for protocol, audit_relative, table_relative in COHORTS:
        audit_path, source_table = ROOT / audit_relative, ROOT / table_relative
        audit = json.loads(audit_path.read_text())
        if audit["result_table_sha256"] != sha(source_table) or audit["summary_rows"] != 9:
            raise ValueError(f"unverified three-system result table: {protocol}")
        sources[protocol] = {"audit": sha(audit_path), "table": sha(source_table)}
        with source_table.open(newline="") as stream:
            for source in csv.DictReader(stream):
                system = source["system"]
                variant = source.get("variant") or source.get("mode")
                rows.append({"protocol": protocol,
                             "system": system, "backbone": source["backbone"],
                             "activation": "not_varied_in_protocol",
                             "variant": variant,
                             "supervised_train_labels": 20000 if system == "ieee118_acpf" else 10000,
                             "geometry_centers": 1024 if system == "ieee118_acpf" else 512,
                             "geometry_center_states_within_supervised_subset": "all",
                             "mse_mean": source["mse_mean"],
                             "mse_sample_sd": source["mse_sample_sd"],
                             "residual_mean": source["residual_mean"],
                             "residual_sample_sd": source["residual_sample_sd"],
                             "trainable_parameters": (source.get("trainable_real_parameters")
                                                      or source.get("total_real_parameters")),
                             "mse_wins_vs_original": source.get("mse_win_count_vs_original") or source.get("mse_wins_vs_original"),
                             "mse_wins_vs_generic": source.get("mse_win_count_vs_generic") or source.get("mse_wins_vs_generic"),
                             "same_backbone": True,
                             "geometry_gate_certified": False})
    for protocol, summary_relative, verifier_relative in LOW_LABEL:
        summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
        summary = json.loads(summary_path.read_text())
        verifier = json.loads(verifier_path.read_text())
        if (summary["status"] != "E06_IEEE_LOWLABEL_HOLDOUT_EVALUATED_EXPLORATORY" or
                verifier["status"] != "PASS_E06_IEEE_LOWLABEL_HOLDOUT_REPLAY" or
                verifier["source_hashes"]["evaluation"] != sha(summary_path) or
                summary["test_or_holdout_used_for_selection"]):
            raise ValueError(f"unverified low-label result: {protocol}")
        sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
        center_overlap = (len(center_indices) if protocol.endswith("centers_included")
                          else random_center_overlap)
        for variant in ("original", "physics", "generic"):
            source = summary["summaries"][variant]
            rows.append({"protocol": protocol, "system": "ieee118_acpf",
                         "backbone": "discrete_node_DeepONet", "activation": "gelu", "variant": variant,
                         "supervised_train_labels": 2000, "geometry_centers": 1024,
                         "geometry_center_states_within_supervised_subset": center_overlap,
                         "mse_mean": source["mse_mean"],
                         "mse_sample_sd": source["mse_sample_sd"],
                         "residual_mean": source["residual_mean"],
                         "residual_sample_sd": source["residual_sample_sd"],
                         "trainable_parameters": source["trainable_parameters"],
                         "mse_wins_vs_original": (sum(row["physics_minus_original_mse"] < 0
                                                     for row in summary["paired"])
                                                  if variant == "physics" else ""),
                         "mse_wins_vs_generic": (summary["physics_mse_wins_vs_generic"]
                                                 if variant == "physics" else ""),
                         "same_backbone": True,
                         "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = CAPACITY_V4
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_CAPACITY_V4_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_CAPACITY_V4_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified no-aux capacity cohort")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, source in summary["summaries"].items():
        group = [row for row in summary["rows"] if row["mode"] == variant]
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "gelu", "variant": variant,
                     "supervised_train_labels": 2000, "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": source["mse_mean"],
                     "mse_sample_sd": source["mse_sample_sd"],
                     "residual_mean": source["residual_mean"],
                     "residual_sample_sd": float(np.std(
                         [row["physical_residual_mean"] for row in group], ddof=1)),
                     "trainable_parameters": source["trainable_parameters"],
                     "mse_wins_vs_original": (sum(row["physics_minus_original_mse"] < 0
                                                 for row in summary["paired"])
                                              if variant == "physics" else ""),
                     "mse_wins_vs_generic": (sum(row["physics_minus_random_projector_no_aux_mse"] < 0
                                                for row in summary["paired"])
                                             if variant == "physics" else ""),
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = ACTIVATION_V5
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_ACTIVATION_V5_PHYSICAL_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_ACTIVATION_V5_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified activation-sweep cohort")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for activation, variants in summary["summaries"].items():
        paired = [row for row in summary["paired"] if row["activation"] == activation]
        for variant, result in variants.items():
            rows.append({"protocol": protocol, "system": "ieee118_acpf",
                         "backbone": "discrete_node_DeepONet", "activation": activation,
                         "variant": variant, "supervised_train_labels": 2000,
                         "geometry_centers": 1024,
                         "geometry_center_states_within_supervised_subset": 1024,
                         "mse_mean": result["mse_mean"],
                         "mse_sample_sd": result["mse_sample_sd"],
                         "residual_mean": result["residual_mean"],
                         "residual_sample_sd": result["residual_sample_sd"],
                         "trainable_parameters": result["trainable_parameters"],
                         "mse_wins_vs_original": (sum(row["physics_minus_original_mse"] < 0
                                                     for row in paired)
                                                  if variant == "physics" else ""),
                         "mse_wins_vs_generic": (sum(row["physics_minus_noaux_mse"] < 0
                                                    for row in paired)
                                                 if variant == "physics" else ""),
                         "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = SCALE_V6
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_SOFTPLUS_V6_PHYSICAL_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_SOFTPLUS_V6_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified Softplus scale cohort")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "softplus",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"],
                     "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": "", "mse_wins_vs_generic": "",
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = RESIDUAL_V9
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_RESIDUAL_V9_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_RESIDUAL_V9_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified residual-informed control")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "softplus",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"], "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": "", "mse_wins_vs_generic": "",
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = FILM_V8
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_FILM_V8_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_FILM_V8_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified FiLM control")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "softplus",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"], "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": "", "mse_wins_vs_generic": "",
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = GRID_V7
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_SOFTPLUS_SCALE_GRID_V7_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_SOFTPLUS_SCALE_GRID_V7_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified Softplus scale grid")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        scale = "original" if variant == "original" else variant.split("_")[1]
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "softplus",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"], "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": "", "mse_wins_vs_generic": "",
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = ALIGNED_RANDOM_V14
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_ALIGNED_RANDOM_V14_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_ALIGNED_RANDOM_V14_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified aligned-random geometry control")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "gelu",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"],
                     "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": (sum(row["physics_minus_original_mse"] < 0
                                                 for row in summary["paired"])
                                              if variant == "physics" else ""),
                     "mse_wins_vs_generic": (sum(row["physics_minus_aligned_random_mse"] < 0
                                                for row in summary["paired"])
                                             if variant == "physics" else ""),
                     "offline_response_calls_per_seed": (8192 if variant != "original" else 0),
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = CORRECTED_V18
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_DIMENSION_CORRECTED_V18_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_DIMENSION_CORRECTED_V18_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified dimension-corrected geometry cohort")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "gelu",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"], "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": (sum(row["physical_minus_original_mse"] < 0
                                                 for row in summary["paired"])
                                              if variant == "physical_corrected" else ""),
                     "mse_wins_vs_generic": (sum(row["physical_minus_random_mse"] < 0
                                                for row in summary["paired"])
                                             if variant == "physical_corrected" else ""),
                     "offline_response_calls_per_seed": (8192 if variant != "original" else 0),
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = SCALE_V17
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_SCALE_V17_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_SCALE_V17_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified equal-budget validation scale scan")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "gelu",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"], "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": "",
                     "mse_wins_vs_generic": "",
                     "offline_response_calls_per_seed": (8192 if variant != "original" else 0),
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = FACTORIAL_V16
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_PROJECTOR_TARGET_V16_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_PROJECTOR_TARGET_V16_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified projector-target factorial")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "gelu",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"], "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": "", "mse_wins_vs_generic": "",
                     "offline_response_calls_per_seed": (8192 if variant != "original" else 0),
                     "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = RHO_ONLY_V15
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "E06_IEEE_RHO_ONLY_V15_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_RHO_ONLY_V15_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified rho-only geometry control")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "gelu",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"], "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": (sum(row["physical_minus_original_mse"] < 0
                                                 for row in summary["paired"])
                                              if variant == "physical_rho" else ""),
                     "mse_wins_vs_generic": (sum(row["physical_minus_random_mse"] < 0
                                                for row in summary["paired"])
                                             if variant == "physical_rho" else ""),
                     "offline_response_calls_per_seed": (8192 if variant != "original" else 0),
                     "same_backbone": True, "geometry_gate_certified": False})
    for (protocol, summary_relative, verifier_relative, expected_status,
         expected_replay, response_calls) in EXACT_RANK5_V19_V20:
        summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
        summary = json.loads(summary_path.read_text())
        verifier = json.loads(verifier_path.read_text())
        if (summary["status"] != expected_status or
                verifier["status"] != expected_replay or
                verifier["source_hashes"]["evaluation"] != sha(summary_path) or
                summary["test_or_holdout_used_for_selection"] or
                len(summary["rows"]) != 9):
            raise ValueError(f"unverified revised exact-rank5 cohort: {protocol}")
        sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
        for variant, result in summary["summaries"].items():
            rows.append({"protocol": protocol, "system": "ieee118_acpf",
                         "backbone": "discrete_node_DeepONet", "activation": "gelu",
                         "variant": variant, "supervised_train_labels": 2000,
                         "geometry_centers": 1024,
                         "geometry_center_states_within_supervised_subset": 1024,
                         "mse_mean": result["mse_mean"],
                         "mse_sample_sd": result["mse_sample_sd"],
                         "residual_mean": result["residual_mean"],
                         "residual_sample_sd": result["residual_sample_sd"],
                         "trainable_parameters": result["trainable_parameters"],
                         "mse_wins_vs_original": (sum(row["physical_minus_original_mse"] < 0
                                                     for row in summary["paired"])
                                                  if variant == "physical_exact" else ""),
                         "mse_wins_vs_generic": (sum(row["physical_minus_random_mse"] < 0
                                                    for row in summary["paired"])
                                                 if variant == "physical_exact" else ""),
                         "offline_response_calls_per_seed": (response_calls if variant != "original" else 0),
                         "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = EXACT_RANK10_V21
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "GYPJ_IEEE_EXACT_RANK10_V21_HOLDOUT_EVALUATED_DIAGNOSTIC" or
            verifier["status"] != "PASS_GYPJ_IEEE_EXACT_RANK10_V21_HOLDOUT_REPLAY_DIAGNOSTIC" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"] or len(summary["rows"]) != 9):
        raise ValueError("unverified exact-rank10 discriminator")
    sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "gelu",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"],
                     "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": (sum(row["physical_minus_original_mse"] < 0
                                                 for row in summary["paired"])
                                              if variant == "physical_exact10" else ""),
                     "mse_wins_vs_generic": (sum(row["physical_minus_random_mse"] < 0
                                                for row in summary["paired"])
                                             if variant == "physical_exact10" else ""),
                     "offline_response_calls_per_seed": (101376 if variant != "original" else 0),
                     "same_backbone": True, "geometry_gate_certified": False})
    for (protocol, summary_relative, verifier_relative, expected_status,
         expected_replay, response_calls) in STABLE_RANK4_V25_V26:
        summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
        summary = json.loads(summary_path.read_text())
        verifier = json.loads(verifier_path.read_text())
        if (summary["status"] != expected_status or
                verifier["status"] != expected_replay or
                verifier["source_hashes"]["evaluation"] != sha(summary_path) or
                summary["test_or_holdout_used_for_selection"] or
                len(summary["rows"]) != 9):
            raise ValueError(f"unverified stable-rank4 cohort: {protocol}")
        sources[protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
        for variant, result in summary["summaries"].items():
            rows.append({"protocol": protocol, "system": "ieee118_acpf",
                         "backbone": "discrete_node_DeepONet", "activation": "gelu",
                         "variant": variant, "supervised_train_labels": 2000,
                         "geometry_centers": 1024,
                         "geometry_center_states_within_supervised_subset": 1024,
                         "mse_mean": result["mse_mean"],
                         "mse_sample_sd": result["mse_sample_sd"],
                         "residual_mean": result["residual_mean"],
                         "residual_sample_sd": result["residual_sample_sd"],
                         "trainable_parameters": result["trainable_parameters"],
                         "mse_wins_vs_original": (sum(row["physical_minus_original_mse"] < 0
                                                     for row in summary["paired"])
                                                  if variant == "physical_exact4" else ""),
                         "mse_wins_vs_generic": (sum(row["physical_minus_random_mse"] < 0
                                                    for row in summary["paired"])
                                                 if variant == "physical_exact4" else ""),
                         "offline_response_calls_per_seed": (response_calls if variant != "original" else 0),
                         "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = HEAT_ALIGNED_V27
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    if (summary["status"] != "GYPJ_HEAT_FNO_ALIGNED_V27_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_GYPJ_HEAT_FNO_ALIGNED_V27_HOLDOUT_REPLAY_EXPLORATORY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["test_or_holdout_used_for_selection"] or
            summary["bank_seed_model_rows"] != 27 or
            summary["distinct_training_jobs"] != 21 or
            set(summary["by_bank"]) != {"101", "202", "303"}):
        raise ValueError("unverified Heat aligned FNO bank series")
    for bank in (101, 202, 303):
        bank_protocol = f"{protocol}_bank{bank}"
        sources[bank_protocol] = {"summary": sha(summary_path), "verifier": sha(verifier_path)}
        bank_summary = summary["by_bank"][str(bank)]
        for variant, result in bank_summary["summaries"].items():
            rows.append({"protocol": bank_protocol, "system": "nonlinear_heat_fem",
                         "backbone": "PairedHeatFNO_width20", "activation": "gelu",
                         "variant": variant, "supervised_train_labels": 10000,
                         "geometry_centers": 512,
                         "geometry_center_states_within_supervised_subset": 512,
                         "mse_mean": result["mse_mean"],
                         "mse_sample_sd": result["mse_sample_sd"],
                         "residual_mean": result["residual_mean"],
                         "residual_sample_sd": result["residual_sample_sd"],
                         "trainable_parameters": result["trainable_parameters"],
                         "mse_wins_vs_original": (bank_summary["mse_wins_vs_original"]
                                                  if variant == "physics" else ""),
                         "mse_wins_vs_generic": (bank_summary["mse_wins_vs_generic"]
                                                 if variant == "physics" else ""),
                         "offline_response_calls_per_seed": (4096 if variant != "original" else 0),
                         "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = HEAT_SCALE_V28
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    scan_path = ROOT / "audits/gypj_heat_scale_v28_validation_scan.json"
    scan = json.loads(scan_path.read_text())
    if (summary["status"] != "GYPJ_HEAT_FNO_SCALE_V28_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_GYPJ_HEAT_FNO_SCALE_V28_HOLDOUT_REPLAY_EXPLORATORY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["source_hashes"]["validation_scan"] != sha(scan_path) or
            scan["status"] != "PASS_GYPJ_HEAT_SCALE_V28_VALIDATION_SELECTED_HOLDOUT_UNREAD" or
            scan["candidate_rows"] != 108 or
            summary["test_or_holdout_used_for_selection"] or
            summary["bank_seed_model_rows"] != 27 or
            set(summary["by_bank"]) != {"101", "202", "303"}):
        raise ValueError("unverified Heat equal-grid scale cohort")
    for bank in (101, 202, 303):
        bank_protocol = f"{protocol}_bank{bank}"
        sources[bank_protocol] = {"summary": sha(summary_path),
                                  "verifier": sha(verifier_path), "scan": sha(scan_path)}
        bank_summary = summary["by_bank"][str(bank)]
        for variant, result in bank_summary["summaries"].items():
            rows.append({"protocol": bank_protocol, "system": "nonlinear_heat_fem",
                         "backbone": "PairedHeatFNO_width20", "activation": "gelu",
                         "variant": variant, "supervised_train_labels": 10000,
                         "geometry_centers": 512,
                         "geometry_center_states_within_supervised_subset": 512,
                         "mse_mean": result["mse_mean"],
                         "mse_sample_sd": result["mse_sample_sd"],
                         "residual_mean": result["residual_mean"],
                         "residual_sample_sd": result["residual_sample_sd"],
                         "trainable_parameters": result["trainable_parameters"],
                         "mse_wins_vs_original": (sum(row["physics_minus_original_mse"] < 0
                                                     for row in bank_summary["paired"])
                                                  if variant == "physics" else ""),
                         "mse_wins_vs_generic": (bank_summary["mse_wins_vs_generic"]
                                                 if variant == "physics" else ""),
                         "offline_response_calls_per_seed": 0,
                         "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = KURAMOTO_ALIGNED_V29
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    target_audit_path = ROOT / "audits/gypj_kuramoto_aligned_v29_target_verification.json"
    target_audit = json.loads(target_audit_path.read_text())
    if (summary["status"] != "GYPJ_KURAMOTO_ALIGNED_V29_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_V29_HOLDOUT_REPLAY_EXPLORATORY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            target_audit["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGET_REPLAY" or
            summary["test_or_holdout_used_for_selection"] or
            summary["bank_seed_model_rows"] != 27 or
            summary["distinct_training_jobs"] != 21 or
            set(summary["by_bank"]) != {"101", "202", "303"}):
        raise ValueError("unverified Kuramoto aligned DeepONet bank series")
    for bank in (101, 202, 303):
        bank_protocol = f"{protocol}_bank{bank}"
        sources[bank_protocol] = {"summary": sha(summary_path),
                                  "verifier": sha(verifier_path),
                                  "target_audit": sha(target_audit_path)}
        bank_summary = summary["by_bank"][str(bank)]
        for variant, result in bank_summary["summaries"].items():
            rows.append({"protocol": bank_protocol, "system": "kuramoto64",
                         "backbone": "PairedDeepONet_width284_rank96", "activation": "relu",
                         "variant": variant, "supervised_train_labels": 10000,
                         "geometry_centers": 512,
                         "geometry_center_states_within_supervised_subset": 512,
                         "mse_mean": result["mse_mean"],
                         "mse_sample_sd": result["mse_sample_sd"],
                         "residual_mean": result["residual_mean"],
                         "residual_sample_sd": result["residual_sample_sd"],
                         "trainable_parameters": result["trainable_parameters"],
                         "mse_wins_vs_original": (bank_summary["mse_wins_vs_original"]
                                                  if variant == "physics" else ""),
                         "mse_wins_vs_generic": (bank_summary["mse_wins_vs_generic"]
                                                 if variant == "physics" else ""),
                         "offline_response_calls_per_seed": (4096 if variant != "original" else 0),
                         "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = KURAMOTO_FROZEN_V31
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    lock_path = ROOT / "configs/gypj_e06_kuramoto_frozen_locked_v31.json"
    lock = json.loads(lock_path.read_text())
    if (summary["status"] != "GYPJ_KURAMOTO_FROZEN_V31_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_GYPJ_KURAMOTO_FROZEN_V31_HOLDOUT_REPLAY_EXPLORATORY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["source_hashes"]["lock"] != sha(lock_path) or
            lock["status"] != "LOCKED_GYPJ_KURAMOTO_FROZEN_STRONG_BACKBONE_V31" or
            summary["test_or_holdout_used_for_selection"] or
            summary["bank_seed_model_rows"] != 27 or
            summary["distinct_adapter_trainings"] != 18 or
            set(summary["by_bank"]) != {"101", "202", "303"}):
        raise ValueError("unverified frozen Kuramoto plugin bank series")
    for bank in (101, 202, 303):
        bank_protocol = f"{protocol}_bank{bank}"
        sources[bank_protocol] = {"summary": sha(summary_path),
                                  "verifier": sha(verifier_path),
                                  "lock": sha(lock_path)}
        bank_summary = summary["by_bank"][str(bank)]
        for variant, result in bank_summary["summaries"].items():
            rows.append({"protocol": bank_protocol, "system": "kuramoto64",
                         "backbone": "frozen_trained_PairedDeepONet_width284_rank96",
                         "activation": "relu", "variant": variant,
                         "supervised_train_labels": 10000,
                         "geometry_centers": 512,
                         "geometry_center_states_within_supervised_subset": 512,
                         "mse_mean": result["mse_mean"],
                         "mse_sample_sd": result["mse_sample_sd"],
                         "residual_mean": result["residual_mean"],
                         "residual_sample_sd": result["residual_sample_sd"],
                         "trainable_parameters": result["trainable_parameters"],
                         "total_model_parameters": (239660 if variant == "original" else 285507),
                         "mse_wins_vs_original": (bank_summary["mse_wins_vs_original"]
                                                  if variant == "physics" else ""),
                         "mse_wins_vs_generic": (bank_summary["mse_wins_vs_generic"]
                                                 if variant == "physics" else ""),
                         "offline_response_calls_per_seed": (4096 if variant != "original" else 0),
                         "same_backbone": True, "geometry_gate_certified": False})
    protocol, summary_relative, verifier_relative = RANK10_SCALE_V32
    summary_path, verifier_path = ROOT / summary_relative, ROOT / verifier_relative
    summary = json.loads(summary_path.read_text())
    verifier = json.loads(verifier_path.read_text())
    scan_path = ROOT / "audits/gypj_ieee_rank10_exact_scale_v32_validation_scan.json"
    scan = json.loads(scan_path.read_text())
    if (summary["status"] != "GYPJ_IEEE_RANK10_EXACT_SCALE_V32_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_GYPJ_IEEE_RANK10_EXACT_SCALE_V32_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["source_hashes"]["scan"] != sha(scan_path) or
            scan["status"] != "PASS_GYPJ_IEEE_RANK10_EXACT_SCALE_V32_VALIDATION_HOLDOUT_UNREAD" or
            scan["candidate_rows"] != 48 or
            summary["test_or_holdout_used_for_selection"] or len(summary["rows"]) != 9):
        raise ValueError("unverified rank-10 symmetric scale test")
    sources[protocol] = {"summary": sha(summary_path),
                         "verifier": sha(verifier_path), "scan": sha(scan_path)}
    for variant, result in summary["summaries"].items():
        rows.append({"protocol": protocol, "system": "ieee118_acpf",
                     "backbone": "discrete_node_DeepONet", "activation": "gelu",
                     "variant": variant, "supervised_train_labels": 2000,
                     "geometry_centers": 1024,
                     "geometry_center_states_within_supervised_subset": 1024,
                     "mse_mean": result["mse_mean"],
                     "mse_sample_sd": result["mse_sample_sd"],
                     "residual_mean": result["residual_mean"],
                     "residual_sample_sd": result["residual_sample_sd"],
                     "trainable_parameters": result["trainable_parameters"],
                     "mse_wins_vs_original": (sum(row["physical_minus_original_mse"] < 0
                                                 for row in summary["paired"])
                                              if variant == "physical_exact10" else ""),
                     "mse_wins_vs_generic": (sum(row["physical_minus_random_mse"] < 0
                                                for row in summary["paired"])
                                             if variant == "physical_exact10" else ""),
                     "offline_response_calls_per_seed": 0,
                     "same_backbone": True, "geometry_gate_certified": False})
    for row in rows:
        if (row["protocol"].startswith(HEAT_ALIGNED_V27[0]) or
                row["protocol"].startswith(HEAT_SCALE_V28[0])) and row["variant"] != "original":
            row["geometry_target_contract"] = "heat_real_aligned_physical_random_pi_archived_gate_unresolved"
        elif row["protocol"].startswith(KURAMOTO_ALIGNED_V29[0]) and row["variant"] != "original":
            row["geometry_target_contract"] = "kuramoto_real_aligned_physical_random_pi_archived_gate_unresolved"
        elif row["protocol"].startswith(KURAMOTO_FROZEN_V31[0]) and row["variant"] != "original":
            row["geometry_target_contract"] = "kuramoto_real_aligned_frozen_backbone_archived_gate_unresolved"
        elif row["system"] != "ieee118_acpf":
            row["geometry_target_contract"] = "archived_gate_unresolved"
        elif (row["variant"] in ("original", "film", "residual_control") or
              "no_aux" in row["variant"] or "noaux" in row["variant"]):
            row["geometry_target_contract"] = "no_rho_pi_auxiliary_targets"
        elif row["protocol"] == CORRECTED_V18[0]:
            row["geometry_target_contract"] = "actual_rank10_dimension_weighted_pi_shared_trace_rho_proxy"
        elif row["protocol"] in {item[0] for item in EXACT_RANK5_V19_V20}:
            row["geometry_target_contract"] = "revised_rank5_80pct_exact_trace_not_submitted_gate"
        elif row["protocol"] == EXACT_RANK10_V21[0]:
            row["geometry_target_contract"] = "rank10_90pct_exact_trace_rho_at_allocation_scale_gate_failed"
        elif row["protocol"] == RANK10_SCALE_V32[0]:
            row["geometry_target_contract"] = "rank10_90pct_exact_trace_frozen_equal_scale_gate_failed"
        elif row["protocol"] in {item[0] for item in STABLE_RANK4_V25_V26}:
            row["geometry_target_contract"] = "independent_rank4_80pct_exact_trace_local_gate_failed"
        else:
            row["geometry_target_contract"] = "legacy_unweighted_pi_rank10_projector_mislabeled_rank5"
    table.parent.mkdir(parents=True, exist_ok=True)
    columns = ("protocol", "system", "backbone", "activation", "variant",
               "supervised_train_labels", "geometry_centers",
               "geometry_center_states_within_supervised_subset", "mse_mean",
               "mse_sample_sd", "residual_mean", "residual_sample_sd",
               "trainable_parameters", "total_model_parameters", "mse_wins_vs_original",
               "mse_wins_vs_generic", "offline_response_calls_per_seed",
               "geometry_target_contract",
               "same_backbone", "geometry_gate_certified")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for row in rows)
    report = {"status": "PASS_E06_OPERATOR_EVIDENCE_MATRIX_WITH_PROTOCOL_BOUNDARIES",
              "rows": len(rows), "protocols": list(sources),
              "source_hashes": sources,
              "result_table_sha256": sha(table),
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "scope": "Never pair values across protocols. V14-V17 IEEE targets omitted dimension weights and mislabeled the rank-10 projector rank 5. V18 corrected rank-10 pi but physical wins only 1/3 MSE vs valid random. V19/V20 revised rank-5 and V25/V26 independently estimated rank-4 exact traces yield 3/3 physical MSE wins over equal-capacity random on paired IEEE holdouts. V21 exact traces under submitted 90%-mass rank 10 yield only 1/3 physical MSE/residual wins. V32 symmetric eight-scale validation scan of frozen V21 checkpoints selects original 0.01 for both arms; new holdout physical rank-10 MSE wins are 0/3 vs original and 1/3 vs equal-capacity random. V24 revised numeric gate source uses allocation rather than global directions for rho and fails independently split S_rho/S_pi. Heat FNO V27 uses all three train-center banks with aligned real physical/random pi and equal capacity; physical MSE wins 1/3, 2/3, 1/3 with sign-changing tiny effects. V28 equal validation-scale scan selects original 0.01 for all arms and remains mixed. Kuramoto jointly trained DeepONet V29 physical MSE loses to original 0/3 per bank and shows near-zero modulation. V31 freezes an active trained original DeepONet and trains only physical/random 45,847-parameter adapters under the same valid aligned target banks; physical beats original MSE 3/3 per bank but physical-over-equal-capacity-random wins are 1/3, 2/3, 0/3. V31 total model parameters are 285,507 versus 239,660 in the original, while only the adapter is trainable. These protocol differences are kept separate. Appendix J and separately calibrated h_rho remain uncertified; offline geometry costs remain separate."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.out.resolve(), args.table.resolve())
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
