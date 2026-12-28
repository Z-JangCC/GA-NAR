"""Assemble the complete LrKz Q1-Q4 evidence and submission reply."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.build_lrkz_cross_system_data_v74 import sha


def embedded_markdown(path: Path) -> str:
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            line = "### " + line[3:]
        lines.append(line)
    return "\n".join(lines).strip()


def build(root: Path, output: Path, manifest: Path) -> dict:
    response_path = root / "outputs/LRKZ_ICLR2027_SUBMISSION_RESPONSE_5000.md"
    response_audit_path = root / "audits/lrkz_submission_5000_verification.json"
    response_audit = json.loads(response_audit_path.read_text())
    if (response_audit["status"] != "PASS_LRKZ_ICLR2027_RESPONSE_UNDER_5000_V108" or
            response_audit["source_hashes"]["response"] != sha(response_path)):
        raise ValueError("V104 submission reply is not current and verified")
    verification_paths = {
        "legacy_heat": root / "audits/lrkz_q1_heat_lineage.json",
        "heat_protocol_ledger": root / "audits/lrkz_heat_protocol_ledger_v104.json",
        "strict_main_matrix": root / "audits/lrkz_strict_main_matrix_v102.json",
        "eq96_access": root / "audits/lrkz_eq96_test_access.json",
        "gate_original": root / "audits/lrkz_q2_archived_gate_table.json",
        "gate_checkpoint_chain": root / "audits/lrkz_archived_gate_checkpoint_chain_v102.json",
        "gate_ieee_revised": root / "audits/abok_v21_ieee_independent_gate_verification.json",
        "gate_other_revised": root / "audits/lrkz_other_systems_gate_v50_verification.json",
        "nrgd_interface": root / "audits/lrkz_nrgd_interface_summary.json",
        "h7_selection": root / "audits/lrkz_q3_selection_exact.json",
        "full18_controls": root / "audits/lrkz_full18_v33_holdout_verification.json",
        "v66_five_arm": root / "audits/lrkz_equal_search_v66_holdout_verification.json",
        "v71_three_arm": root / "audits/lrkz_calibrated_v71_holdout_verification.json",
        "v75_four_system": root / "audits/lrkz_cross_system_v75_holdout_verification.json",
        "v77_three_new_system": root / "audits/lrkz_new_domains_v77_holdout_verification.json",
        "seven_system_synthesis": root / "audits/lrkz_seven_system_cross_domain_synthesis_v77.json",
        "v79_common_activation_training": root / "audits/lrkz_common_activation_v79_training_verification.json",
        "v80_common_grid": root / "audits/lrkz_common_grid_v80_holdout_verification.json",
        "v81_physical_consistency": root / "audits/lrkz_physical_consistency_v81_verification.json",
        "v82_unified_physics": root / "audits/lrkz_unified_ten_system_physics_v82.json",
        "v84_completion": root / "audits/lrkz_relu_swiglu_v84_training_verification.json",
        "v85_four_activation": root / "audits/lrkz_four_activation_v85_holdout_verification.json",
        "v86_drs_response": root / "audits/lrkz_drs_response_v86_verification.json",
        "v87_drs_curvature_table": root / "audits/lrkz_four_activation_drs_physics_v87.json",
        "v89_drs_stress": root / "audits/lrkz_drs_stress_v89_verification.json",
        "v90_drs_stress_table": root / "audits/lrkz_four_activation_drs_stress_v90.json",
        "v91_fair_training": root / "audits/lrkz_fair_controls_v91_training_verification.json",
        "v92_fair_evaluation": root / "audits/lrkz_fair_controls_v92_verification.json",
        "v97_exact_trace_targets": root / "audits/lrkz_exact_response_trace_v97_verification.json",
        "v99_exact_trace_training": root / "audits/lrkz_exact_trace_training_v99_verification.json",
        "v100_exact_trace_evaluation": root / "audits/lrkz_exact_trace_v100_verification.json",
        "v103_paired_q4": root / "audits/lrkz_paired_q4_v103.json",
        "v103_soft_u_supplement": root / "audits/lrkz_soft_u_ten_system_v103.json",
        "v106_random_exact_u_training": root / "audits/lrkz_factorial_ru_v106_verification.json",
        "v107_factorial_evaluation": root / "audits/lrkz_factorial_v107_verification.json",
        "v107_factorial_table": root / "audits/lrkz_factorial_v107_table.json",
        "v13_manuscript_qa": root / "outputs/manuscript_draft_v13_lrkz/DRAFT_QA_V13.json",
        "v13_manuscript_manifest": root / "outputs/manuscript_draft_v13_lrkz/LRKZ_V13_MANIFEST.json",
        "revision_plan_audit": root / "audits/lrkz_revision_plan_v109.json",
    }
    source = {name: json.loads(path.read_text()) for name, path in verification_paths.items()}
    if (source["legacy_heat"]["status"] != "LRKZ_Q1_HEAT_PER_CHECKPOINT_LINEAGE_COMPLETE" or
            source["heat_protocol_ledger"]["status"] !=
                "PASS_LRKZ_V104_HEAT_ACTIVATION_PROTOCOL_LEDGER" or
            source["strict_main_matrix"]["status"] !=
                "PASS_LRKZ_V102_108_STRICT_CHECKPOINT_SPOT_AND_VECTOR_REPLAY" or
            source["strict_main_matrix"]["models"] != 108 or
            source["gate_checkpoint_chain"]["status"] !=
                "PASS_LRKZ_ARCHIVED_GATE_TO_TABLE3_54_CHECKPOINT_CHAIN" or
            source["gate_checkpoint_chain"]["full_checkpoints"] != 54 or
            source["eq96_access"]["status"] != "LRKZ_EQ96_21_CHECKPOINT_TRAIN_BANK_INTERPOLATION_REPLAY" or
            source["gate_original"]["status"] != "LRKZ_Q2_ARCHIVED_END_TO_END_GATE_TABLE_VERIFIED" or
            source["h7_selection"]["status"] != "EXACT_DESCRIPTIVE_SELECTION_AUDIT_LEGACY_PROTOCOLS" or
            source["full18_controls"]["models"] != 162 or
            source["v66_five_arm"]["status"] != "PASS_LRKZ_V66_105_SELECTED_CHECKPOINT_VECTOR_REPLAY" or
            source["v71_three_arm"]["models"] != 63 or
            source["v75_four_system"]["models"] != 72 or
            source["v77_three_new_system"]["models"] != 54 or
            source["seven_system_synthesis"]["models"] != 126 or
            source["v79_common_activation_training"]["models"] != 27 or
            source["v80_common_grid"]["models"] != 180 or
            source["v81_physical_consistency"]["models"] != 180 or
            source["v82_unified_physics"]["models"] != 180 or
            source["v84_completion"]["models"] != 144 or
            source["v85_four_activation"]["models"] != 360 or
            source["v86_drs_response"]["models"] != 360 or
            source["v87_drs_curvature_table"]["models"] != 360 or
            source["v89_drs_stress"]["models"] != 360 or
            source["v90_drs_stress_table"]["models"] != 360 or
            source["v91_fair_training"]["status"] !=
                "PASS_LRKZ_V91_63_TWO_STAGE_MATCHED_FAIR_CONTROLS" or
            source["v92_fair_evaluation"]["status"] !=
                "PASS_LRKZ_V92_63_FAIR_CONTROL_VECTOR_AND_UNIFORM_REPLAY" or
            source["v91_fair_training"]["models"] != 63 or
            source["v92_fair_evaluation"]["models"] != 63):
        raise ValueError("V92 source audit incomplete")
    if (source["v97_exact_trace_targets"]["status"] !=
            "PASS_LRKZ_V97_EXACT_TRAIN_TRACE_TARGET_REPLAY" or
            source["v99_exact_trace_training"]["status"] !=
            "PASS_LRKZ_V99_63_EXACT_TRACE_MATCHED_CHECKPOINTS" or
            source["v100_exact_trace_evaluation"]["status"] !=
            "PASS_LRKZ_V100_63_EXACT_TRACE_VECTOR_AND_UNIFORM_REPLAY" or
            source["v99_exact_trace_training"]["models"] != 63 or
            source["v100_exact_trace_evaluation"]["models"] != 63 or
            source["v103_paired_q4"]["status"] !=
                "PASS_LRKZ_V103_H7_PAIRED_Q4_DESCRIPTIVE_TABLE" or
            source["v103_paired_q4"]["paired_seeds"] != 42 or
            source["v103_soft_u_supplement"]["status"] !=
                "PASS_LRKZ_V103_TEN_SYSTEM_SOFT_U_SUPPLEMENT" or
            source["v106_random_exact_u_training"]["status"] !=
                "PASS_LRKZ_V106_21_MATCHED_RANDOM_EXACT_UNIFORM_CHECKPOINTS" or
            source["v107_factorial_evaluation"]["status"] !=
                "PASS_LRKZ_V107_84_FACTORIAL_VECTOR_AND_UNIFORM_REPLAY" or
            source["v107_factorial_table"]["status"] !=
                "PASS_LRKZ_V107_FOUR_ARM_FACTORIAL_TABLE" or
            source["v13_manuscript_qa"]["status"] !=
                "PASS_LRKZ_V13_AUTHOR_REVIEW_PDF_QA" or
            source["v13_manuscript_manifest"]["status"] !=
                "LRKZ_V13_AUTHOR_REVIEW_MANUSCRIPT_VERIFIED" or
            source["revision_plan_audit"]["status"] !=
                "PASS_LRKZ_V109_REVISION_PLAN_REQUIRED_ITEMS" or
            source["revision_plan_audit"]["verified_required_items"] != 11):
        raise ValueError("V97/V99/V100 source audit incomplete")
    original = {row["system"]: row for row in source["gate_original"]["rows"]}
    revised = {
        "ieee118_acpf": source["gate_ieee_revised"],
        "kuramoto64": source["gate_other_revised"]["systems"]["kuramoto64"],
        "nonlinear_heat_fem": source["gate_other_revised"]["systems"]["nonlinear_heat_fem"],
    }
    labels = {"ieee118_acpf": "IEEE-118",
              "kuramoto64": "Kuramoto",
              "nonlinear_heat_fem": "Heat FEM"}
    gate_table = ["| System | Archived h/rank/gate | Revised h/rank/gate | E_proj | Q_sub | Q_int | Q_alloc | S_rho | S_pi |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for system, label in labels.items():
        initial = original[system]
        newer = revised[system]
        values = newer["values"]
        gate_table.append(
            f"| {label} | {initial['h_rho']:.2f}/{initial['rank']}/unresolved | "
            f"0.02/{newer['rank']}/pass | " +
            " | ".join(f"{values[key]:.6g}" for key in
                       ("E_proj", "Q_sub", "Q_int", "Q_alloc", "S_rho", "S_pi")) + " |")
    interface = source["nrgd_interface"]
    if interface["status"] != "LRKZ_Q2_NRGD_INTERFACE_SUMMARY_VERIFIED":
        raise ValueError("five-system NRGD interface audit absent")
    interface_rows = {(row["system"], row["method"]): row
                      for row in interface["summaries"]
                      if row["input_class"] == "Deployable input"}
    interface_table = ["| Interface system | NRGD allocation MSE | Random-projector MSE | Intensity-only MSE |",
                       "|---|---:|---:|---:|"]
    for name in ("synthetic", "ieee118_rich", "coupled_duffing",
                 "allen_cahn_2d", "shallow_water_2d"):
        values = [interface_rows[(name, method)]["allocation_mse_mean"]
                  for method in ("NRGD", "Random-projector control",
                                 "Intensity-only control")]
        interface_table.append(f"| {name} | " +
                               " | ".join(f"{value:.7g}" for value in values) + " |")
    selection = source["h7_selection"]
    selection_table = ["| Metric | H7 mean reduction | Other 11 mean reduction | Exact same-system-count subset tail |",
                       "|---|---:|---:|---:|"]
    for key, label in (("mse_reduction", "Standardized MSE"),
                       ("corrected_residual_reduction", "Strict physical residual")):
        metric = selection["metrics"][key]
        selection_table.append(
            f"| {label} | {metric['selected_mean'] * 100:.3f}% | "
            f"{metric['unselected_mean'] * 100:.3f}% | "
            f"{metric['exact_subset_tail']['same_system_counts']['fraction']:.4f} |")
    sources = {
        "main_18_residual": root / "outputs/result_tables/lrkz_legacy_residual_18.md",
        "heat_protocol_ledger": root / "outputs/result_tables/lrkz_heat_protocol_ledger_v104.md",
        "full18_original_controls": root / "outputs/result_tables/lrkz_full18_v33.md",
        "five_arm_equal_search": root / "outputs/result_tables/lrkz_equal_search_v66.md",
        "h7_calibrated_controls": root / "outputs/result_tables/lrkz_calibrated_v71.md",
        "four_system_extension": root / "outputs/result_tables/lrkz_cross_system_v75.md",
        "three_new_system_extension": root / "outputs/result_tables/lrkz_new_domains_v77.md",
        "seven_system_synthesis": root / "outputs/LRKZ_SEVEN_SYSTEM_CROSS_DOMAIN_SYNTHESIS_V77.md",
        "v80_common_activation": root / "outputs/result_tables/lrkz_common_grid_v80.md",
        "v81_physical_consistency": root / "outputs/result_tables/lrkz_physical_consistency_v81.md",
        "v82_unified_physics": root / "outputs/LRKZ_UNIFIED_TEN_SYSTEM_PHYSICS_V82.md",
        "v85_four_activation": root / "outputs/result_tables/lrkz_four_activation_v85.md",
        "v86_metric_rationale": root / "outputs/LRKZ_PHYSICAL_CONSISTENCY_METRIC_RATIONALE_V86.md",
        "v87_drs_response": root / "outputs/LRKZ_FOUR_ACTIVATION_DRS_PHYSICS_V87.md",
        "v90_drs_stress": root / "outputs/LRKZ_FOUR_ACTIVATION_DRS_STRESS_V90.md",
        "v92_fair_controls": root / "outputs/result_tables/lrkz_fair_controls_v92.md",
        "v100_exact_trace_controls": root / "outputs/result_tables/lrkz_exact_trace_v100.md",
        "v103_paired_q4": root / "outputs/result_tables/lrkz_paired_q4_v103.md",
        "v103_soft_u_supplement": root / "outputs/result_tables/lrkz_soft_u_ten_system_v103.md",
        "v107_factorial": root / "outputs/result_tables/lrkz_factorial_v107.md",
    }
    sections = [
        "# LrKz: complete results and rebuttal evidence (V108)",
        "",
        "This file consolidates the four questions and complete reported result matrices. "
        f"The {len(response_path.read_text())}-character submission text is reproduced at the end. "
        "A source matrix is not pooled with another training protocol; all favorable and "
        "unfavorable cells remain visible.",
        "",
        "## Q1 - Heat FEM provenance and authoritative values",
        "",
        embedded_markdown(root / "audits/reconciliation.md"),
        "",
        "### Heat checkpoint and validation-selection ledger",
        "",
        embedded_markdown(sources["heat_protocol_ledger"]),
        "",
        "The authoritative main-table correction is the strict replay of original Table 3 "
        "checkpoints. Appendix H's controlled checkpoints remain a separate cohort. "
        "The main Heat Softplus residual changes from the submitted 1.16855e-4 to "
        "4.15380e-5; baseline 7.19614e-5. Main-table MSE is unchanged. "
        "[Per-checkpoint lineage](../audits/lrkz_q1_heat_lineage.json) and "
        "[checkpoint-selection audit](../audits/abok_q1_checkpoint_configuration.json) "
        "preserve all seeds and evaluator hashes.",
        "The [108-checkpoint strict replay](../audits/lrkz_strict_main_matrix_v102.json) "
        "independently checks every archived main-table checkpoint and vector, "
        "reproducing MSE wins in 18/18 cells and residual wins in 17/18 cells "
        "and 49/54 paired seeds.",
        "",
        "### All 18 original main-table residual settings",
        "",
        embedded_markdown(sources["main_18_residual"]),
        "",
        "## Q2 - Test-time descriptor access and NRGD gates",
        "",
        "Eq. (96)'s generic control interpolates a frozen train-center descriptor bank "
        "using four nearest standardized inputs; it accesses offline training-side physics "
        "but no held-out target, solver or JVP. The Full model uses neural heads. "
        "Appendix J fixes the candidate scale set {0.02, 0.01, 0.005, 0.0025}, "
        "acceptance thresholds and train-only selection. Response rank is system-dependent. "
        "The archived nominal ranks and the newly validated ranks have separate gate status:",
        "",
        *gate_table,
        "",
        "The [54-checkpoint gate-to-training chain]"
        "(../audits/lrkz_archived_gate_checkpoint_chain_v102.json) confirms "
        "that all Table 3 Full checkpoints used the archived geometry files "
        "whose 90%-rule gate did not pass. Revised 80%-rule checks and the "
        "later exact-trace target replay are separate protocols. The Generic "
        "Control interpolates train-bank descriptors, while Full predicts "
        "them with a neural head; the historical H7 comparison changes both "
        "information estimation and model use, so its mechanism interpretation "
        "does not rest on that contrast alone.",
        "",
        "The revised values are independent numeric checks, not retrospective certification "
        "of the archived banks. [Exact 21-checkpoint inference replay]"
        "(../audits/lrkz_eq96_test_access.json) and [archived gate cells]"
        "(../audits/lrkz_q2_archived_gate_table.json) give the complete trace.",
        "Seven additional systems have train-only response ranks 5-8 and passed "
        "derivative-consistency checks (maximum relative discrepancy 3.8e-6). "
        "Those checks are narrower than Appendix J's full geometry gate; they do not "
        "replace its original per-benchmark outcome.",
        "",
        "### Five-system NRGD interface, deployable inputs",
        "",
        "These interface allocation errors compare NRGD against a random projector and "
        "an intensity-only control. They do not stand in for the end-to-end P/R/U test.",
        "",
        *interface_table,
        "",
        "## Q3 - Seven-setting selection versus all 18",
        "",
        "The seven Appendix H settings cover IEEE 3, Kuramoto 2 and Heat 2 activations. "
        "They illustrate how Full modulation compares with capacity and generic "
        "geometry access: in the submitted H7 tables, Full has larger paired MSE "
        "and residual gains than capacity in 5/7 settings and generic geometry in 6/7. "
        "No prespecified seven-setting selection rule is recorded. The exact descriptive audit "
        "finds enrichment in the selected settings; the tail fractions describe "
        "subset ranks, not random-selection p-values:",
        "",
        *selection_table,
        "",
        "### Full 18-setting physical/random/uniform controls",
        "",
        embedded_markdown(sources["full18_original_controls"]),
        "",
        "The full-18 P/R/U matrix gives physical-residual setting wins of 11/18 versus "
        "random orientation and 9/18 versus uniform-allocation supervision. "
        "The V75/V77 experiments below extend this coverage to different system families "
        "under separate, explicitly versioned protocols.",
        "",
        "## Q4 - Reviewer-specified controls and new systems",
        "",
        "### Primary seven-setting exact-U paired comparison",
        "",
        embedded_markdown(sources["v103_paired_q4"]),
        "",
        "The 42 seed-paired differences use the same V100 inputs and report "
        "sample SD without a significance claim. P-R changes projector "
        "orientation together with projector-specific response allocation; "
        "P-U holds physical DRS and intensity fixed and forces uniform "
        "allocation. Heat/ReLU and IEEE/SwiGLU are unfavorable residual "
        "cells and remain visible.",
        "",
        "### Ten-system soft-U cross-domain supplement",
        "",
        embedded_markdown(sources["v103_soft_u_supplement"]),
        "",
        "### Exploratory V106/V107 four-arm factorial follow-up",
        "",
        "R-U adds the random projector with exact uniform allocation. "
        "V106 was designed after V100 outcomes were observed, so this is "
        "sequential exploratory evidence. Its V107 test inputs were newly "
        "generated after all 84 checkpoints froze. Holding allocation "
        "uniform, the physical projector has lower mean raw residual in "
        "5/7 settings; physical allocation at fixed DRS lowers it in "
        "4/7. The full interaction and all negative cells remain visible.",
        "",
        embedded_markdown(sources["v107_factorial"]),
        "",
        "Within the final revised branch-balanced GANR architecture, R retains the "
        "same modulation graph and capacity but uses a rank-matched random projector with "
        "physical allocation recomputed for it. U keeps the physical DRS projector "
        "and physical intensity target while using uniform allocation supervision. "
        "P uses physical geometry. U's target is a soft training loss, so its learned "
        "effective allocation is not guaranteed to be constant at inference. "
        "The sections below are versioned "
        "by architecture, training and test protocol; they cannot be pooled as one run.",
        "",
        "### V66 - H7 five arms with equal validation search",
        "",
        embedded_markdown(sources["five_arm_equal_search"]),
        "",
        "### V71 - H7 revised branch-balanced architecture, three matched arms",
        "",
        embedded_markdown(sources["h7_calibrated_controls"]),
        "",
        "### V75 - Duffing, Allen-Cahn, shallow water, resistor network",
        "",
        embedded_markdown(sources["four_system_extension"]),
        "",
        "### V77 - Three newly implemented chemical, mechanical and electrochemical systems",
        "",
        embedded_markdown(sources["three_new_system_extension"]),
        "",
        "### Seven-system blocked synthesis",
        "",
        embedded_markdown(sources["seven_system_synthesis"]),
        "",
        "### V80 - One common GELU/Softplus grid across ten systems",
        "",
        "The original Appendix H seven settings use different activation subsets. "
        "V79 completed IEEE/Softplus, Kuramoto/Softplus, and Heat/GELU with "
        "the V70 revised architecture and matched P/R/U training. After all "
        "checkpoints froze, V80 generated one fresh 512-input physical holdout "
        "for each of ten systems and evaluated all 180 models. The three original "
        "systems use 400 epochs; extensions use 250, with equal arm budgets "
        "within each system/activation. The original seven Appendix H rows remain "
        "in the preceding V71 matrix.",
        "",
        embedded_markdown(sources["v80_common_activation"]),
        "",
        "### V81 - Physical-consistency distribution and local tangent checks",
        "",
        "P95 and worst-decile residuals test whether average residual improvements "
        "persist on difficult inputs. The relative tangent-consistency defect "
        "independently checks the local equation response to input changes. "
        "For each system 32 frozen test inputs and one unit standardized direction "
        "per input are shared across P/R/U. All 180 tangent arrays and residual tails "
        "were independently replayed. The measured tangent advantage is mixed, "
        "so it is not evidence of universal local derivative consistency.",
        "",
        embedded_markdown(sources["v81_physical_consistency"]),
        "",
        "### V82 - One combined physical-consistency table",
        "",
        embedded_markdown(sources["v82_unified_physics"]),
        "",
        "Additional supervised labels may lower MSE because they directly improve "
        "prediction fitting; that does not ensure better physical consistency. "
        "For example, on V80 Reaction-8/GELU, R has lower standardized MSE "
        "than P (1.1544e-4 versus 1.2137e-4), while P has lower equation "
        "residual (0.0022497 versus 0.0022758). Thus MSE is an auxiliary metric "
        "for this physical-origin claim. A lower physical residual can coexist "
        "with modest MSE changes; it does not logically require MSE to fluctuate.",
        "",
        "### V85 - Four common activations across all ten systems",
        "",
        "V84 added 144 matched ReLU/SwiGLU models, completing ReLU/GELU/Softplus/SwiGLU "
        "for every system. V85 generated new 512-input/system solver holdouts "
        "after all 360 checkpoints froze, and every prediction/residual vector "
        "passed independent replay. The original H7 rows remain separately "
        "reported; no earlier table has been overwritten.",
        "",
        embedded_markdown(sources["v85_four_activation"]),
        "",
        "### V86/V87 - Mechanism-specific physical response curvature",
        "",
        embedded_markdown(sources["v86_metric_rationale"]),
        "",
        embedded_markdown(sources["v87_drs_response"]),
        "",
        "### V88/V89/V90 - New-holdout DRS-aligned equation stress",
        "",
        "V86 showed mixed DRS curvature fidelity, including large ReLU errors. "
        "V88 then locked a distinct direct equation-consistency endpoint: "
        "the governing-equation residual after fixed physical-DRS and complementary "
        "input perturbations. V89 used a new holdout generated after all models "
        "froze; 64 shared physical-validity-checked probes per system were fixed "
        "before scoring P/R/U. V90 reports all 360 models. Since the V88 endpoint "
        "was designed after V86 results were seen, it is an exploratory sequential "
        "follow-up despite the fresh V89 test inputs.",
        "",
        embedded_markdown(sources["v90_drs_stress"]),
        "",
        "### V91/V92 - Reviewer-specified fair projector and exact-uniform allocation controls",
        "",
        "The [control redesign](LRKZ_Q4_FAIR_CONTROL_REDESIGN_V91.md) records the "
        "one-factor P/R/U definitions. R uses a seeded rank-matched QR projector "
        "and allocation recomputed from training-side physical responses; U fixes "
        "the two normalized modulation branches at (0.5,0.5) while preserving "
        "physical DRS and rho. All 63 models share the revised graph and matched "
        "two-stage budgets. Independent training and fresh-test audits passed, "
        "including zero realized U allocation deviation. This strict U differs "
        "from the earlier soft-supervised U cohort. P residual wins 4/7 settings "
        "versus R and 5/7 versus strict U, so the physical-origin effect remains "
        "setting-dependent rather than universal.",
        "",
        embedded_markdown(sources["v92_fair_controls"]),
        "",
        "### V97/V99/V100 - exact response traces and final fresh holdout",
        "",
        embedded_markdown(root / "outputs/LRKZ_Q4_EXACT_TRACE_DIAGNOSIS_V97.md"),
        "",
        embedded_markdown(sources["v100_exact_trace_controls"]),
        "",
        "## Complete seed-level matrices and verification",
        "",
        "| Version | Seed-level data | Independent verification |",
        "|---|---|---|",
        "| V33 full 18 | [CSV](result_tables/lrkz_full18_v33_seeds.csv) | "
        "[audit](../audits/lrkz_full18_v33_holdout_verification.json) |",
        "| V66 five arms | [CSV](result_tables/lrkz_equal_search_v66_seeds.csv) | "
        "[audit](../audits/lrkz_equal_search_v66_holdout_verification.json) |",
        "| V71 H7 revised | [CSV](result_tables/lrkz_calibrated_v71_seeds.csv) | "
        "[audit](../audits/lrkz_calibrated_v71_holdout_verification.json) |",
        "| V75 four systems | [CSV](result_tables/lrkz_cross_system_v75_seeds.csv) | "
        "[audit](../audits/lrkz_cross_system_v75_holdout_verification.json) |",
        "| V77 three new systems | [CSV](result_tables/lrkz_new_domains_v77_seeds.csv) | "
        "[audit](../audits/lrkz_new_domains_v77_holdout_verification.json) |",
        "| V80 ten-system common grid | [CSV](result_tables/lrkz_common_grid_v80_seeds.csv) | "
        "[audit](../audits/lrkz_common_grid_v80_holdout_verification.json) |",
        "| V81 physical consistency | [CSV](result_tables/lrkz_physical_consistency_v81_seeds.csv) | "
        "[audit](../audits/lrkz_physical_consistency_v81_verification.json) |",
        "| V85 four activations | [CSV](result_tables/lrkz_four_activation_v85_seeds.csv) | "
        "[audit](../audits/lrkz_four_activation_v85_holdout_verification.json) |",
        "| V87 DRS curvature | [CSV](result_tables/lrkz_four_activation_drs_physics_v87_seeds.csv) | "
        "[audit](../audits/lrkz_drs_response_v86_verification.json) |",
        "| V90 DRS stress | [CSV](result_tables/lrkz_four_activation_drs_stress_v90_seeds.csv) | "
        "[audit](../audits/lrkz_drs_stress_v89_verification.json) |",
        "| V92 fair exact U | [CSV](result_tables/lrkz_fair_controls_v92_seeds.csv) | "
        "[audit](../audits/lrkz_fair_controls_v92_verification.json) |",
        "| V100 exact-trace controls | [CSV](result_tables/lrkz_exact_trace_v100_seeds.csv) | "
        "[audit](../audits/lrkz_exact_trace_v100_verification.json) |",
        "| V103 H7 paired gains | [CSV](result_tables/lrkz_paired_q4_v103_seeds.csv) | "
        "[audit](../audits/lrkz_paired_q4_v103.json) |",
        "| V107 four-arm factorial | [CSV](result_tables/lrkz_factorial_v107_seeds.csv) | "
        "[audit](../audits/lrkz_factorial_v107_verification.json) |",
        "",
        "The new cross-domain results use a revised calibrated architecture and support "
        "a modest physical-residual contribution. They do not replace the submitted "
        "architecture, certify the original Appendix J, or establish universal MSE superiority. "
        "V77 systems were added after V75 outcomes, so the seven-system p-values "
        "are descriptive across sequential studies.",
        "",
        "## LrKz author-review manuscript v13",
        "",
        "The [48-page v13 manuscript draft]"
        "(manuscript_draft_v13_lrkz/ganar_iclr2027_submission.pdf) "
        "incorporates the verified Heat correction, original gate-to-Table-3 "
        "checkpoint identity, Full/Generic access distinction, seven-setting "
        "exact-U paired table, and separate ten-system soft-U appendix table. "
        "Its [QA](manuscript_draft_v13_lrkz/DRAFT_QA_V13.json) and "
        "[manifest](manuscript_draft_v13_lrkz/LRKZ_V13_MANIFEST.json) "
        "bind the compiled PDF to source audits. This remains an author-review "
        "draft; the submitted PDF was not modified.",
        "",
        "## Plan acceptance audit",
        "",
        embedded_markdown(root / "outputs/LRKZ_REVISION_PLAN_AUDIT_V109.md"),
        "",
        f"## Submission reply ({len(response_path.read_text())} characters)",
        "",
        response_path.read_text().strip(),
        "",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(sections))
    report = {"status": "LRKZ_V108_COMPLETE_FOUR_QUESTION_EVIDENCE_PACKAGE",
              "response_characters": len(response_path.read_text()),
              "result_matrices": len(sources),
              "seed_level_csvs": 14,
              "source_hashes": {"response": sha(response_path),
                                "response_verification": sha(response_audit_path),
                                **{name: sha(path) for name, path in verification_paths.items()},
                                **{name: sha(path) for name, path in sources.items()},
                                "v13_tex": sha(root / "outputs/manuscript_draft_v13_lrkz/ganar_iclr2027_submission.tex"),
                                "v13_pdf": sha(root / "outputs/manuscript_draft_v13_lrkz/ganar_iclr2027_submission.pdf"),
                                "package": sha(output), "builder": sha(Path(__file__))}}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root.resolve(), args.out.resolve(), args.manifest.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "response_characters", "result_matrices", "seed_level_csvs")},
                     indent=2))


if __name__ == "__main__":
    main()
