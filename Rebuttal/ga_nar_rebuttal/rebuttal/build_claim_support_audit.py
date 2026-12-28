"""Bind manuscript claims to current evidence and conservative wording."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    status = json.loads((root / "status.json").read_text())
    completion = json.loads((root / "audits/completion_audit.json").read_text())
    claims = [
        {"claim": "The submitted layer-wise rho/pi/beta mechanism is verified by the archived Full runs.",
         "status": "UNSUPPORTED",
         "evidence": ["audits/legacy_main_path.json", "audits/legacy_h7_path.json", "audits/locked_candidate_verification.json", "audits/e04j_exact_trace_v7_verification.json", "audits/e04j_exact_targets_v8_verification.json", "audits/g1_revised_supervision_v9_verification.json", "audits/g1_ieee_holdout_v10_quality.json", "audits/g1_physics_training_v10_verification.json", "audits/g1_holdout_v10_verification.json"],
         "reason": "Archived Full checkpoints bypass the layer-wise path. Revised exact-trace train-only targets are learnable, but six paired V9 runs have mixed MSE/residual outcomes. On a new real-solver holdout, V10 physical loss improves residual substantially while worsening MSE. The exact-basis A/B signal ratio is not a gate, and submitted Full supervision remains uncertified.",
         "allowed_wording": "The revised geometry-conditioned candidate learns physical descriptors; a separate differentiable residual improves physical consistency at a prediction-MSE cost on an independent holdout. The submitted layer-wise Full mechanism remains unverified."},
        {"claim": "Physical NRGD geometry causes the reported gains.",
         "status": "BLOCKED",
         "evidence": ["audits/gate_j_summary.csv", "audits/ieee_v2_scale_sensitivity.json", "audits/ieee_v3_4096_diagnostic.json", "audits/e04j_budget_pilot_verification.json", "audits/e04j_direction_v3_verification.json", "audits/e04j_rank_holdout_v4_verification.json", "audits/e04j_allocation_direction_v6_verification.json", "audits/e04j_signal_formula_sensitivity.json", "audits/e03_mse_residual_verification.json"],
         "reason": "The submitted 90%-mass projector still fails Q_sub and the full gate. A new 256-direction train bank meets E_proj numerically; a post hoc 80%-mass rank hypothesis meets Q_sub on a disjoint train bank, but requires an explicit method revision. With 64 independent Hutchinson probes and up to 64 allocation directions, S_pi remains zero, including under a formula sensitivity. E03 MSE and residual orderings remain mixed.",
         "allowed_wording": "Higher direction resolution and a separately validated revised rank rule recover two geometry diagnostics, while allocation signal and paper-faithful physical-origin attribution remain unresolved."},
        {"claim": "GA-NAR is superior under an equal physics budget.",
         "status": "UNSUPPORTED",
         "evidence": ["audits/e05_equal_budget_training_verification.json", "audits/e05_label_validity_budget.json", "audits/e05_ieee_cost_v2_quality.json", "audits/e05_ieee_cost_v2_training.json", "audits/e05_heat_geometry_cost_verification.json", "audits/e05_heat_equal_solver_label_quality.json", "audits/e05_heat_equal_solver_training_verification.json"],
         "reason": "In the prospective near-wall-cost IEEE cohort, additional labels outperform the validation-locked candidate on MSE and physical residual, while nominal solver calls differ. Heat's corrected geometry costs 208.85 s; 40960 labels match its 163840 nominal continuation calls but take 421.33 s. Added Heat labels also outperform the candidate on both metrics. Neither budget view certifies the failed-gate candidate or a general equal-cost benefit.",
         "allowed_wording": "Two prospective cost controls favor additional labels over the current geometry-conditioned candidate on both metrics; the IEEE and Heat cohorts match different budget views and do not establish GA-NAR equal-physics-budget superiority."},
        {"claim": "The method is stronger than mature operator baselines across systems.",
         "status": "UNSUPPORTED",
         "evidence": ["audits/e06_first_matrix_warm_start_audit.json", "audits/e06_mse_residual_verification.json", "audits/e06_matched_controls_verification.json", "audits/e06_fno_exploratory_verification.json"],
         "reason": "The first comparator matrix omitted paired warm starts. A replacement matrix and two control classes now report both metrics with exact warm anchors and under 0.05% parameter-count gap, but the legacy layer-wise path is inactive and both matched controls outperform it on Kuramoto. FNO remains Heat-only.",
         "allowed_wording": "The paired-anchor legacy comparison is descriptive and mixed across systems; it does not establish paper-faithful three-system or SOTA superiority."},
        {"claim": "Historical Table 3/9/10 values are fully paper-faithful and internally uniform.",
         "status": "PARTIAL",
         "evidence": ["audits/reconciliation.md", "audits/table3_replayed_all.csv", "audits/h7_replay_verification.json"],
         "reason": "Values are replayed and discrepancies are explained, but legacy paths and evaluator conventions differ.",
         "allowed_wording": "The tables are versioned legacy replays with explicitly disclosed protocol corrections."},
    ]
    report = {"status": "CLAIM_SUPPORT_AUDIT_COMPLETE_NOT_SUBMISSION_READY",
              "completion_status": completion["status"], "gates": status["gates"],
              "claims": claims,
              "principle": "No unsupported claim is promoted by exploratory or failed-gate evidence.",
              "source_hashes": {"geometry_gate": sha(root / "data_store/geometry/ieee118_acpf_v2/gate_summary.json"),
                                "e05_ieee_v2": sha(root / "audits/e05_ieee_cost_v2_training.json"),
                                "e05_heat_nominal_solver": sha(root / "audits/e05_heat_equal_solver_training_verification.json"),
                                "e03_dual_metric": sha(root / "audits/e03_mse_residual_verification.json"),
                                "e06_dual_metric": sha(root / "audits/e06_mse_residual_verification.json"),
                                "e06_matched_controls": sha(root / "audits/e06_matched_controls_verification.json"),
                                "e04j_budget_pilots": sha(root / "audits/e04j_budget_pilot_verification.json"),
                                "e04j_revised_rank_holdout": sha(root / "audits/e04j_rank_holdout_v4_verification.json"),
                                "e04j_allocation_v6": sha(root / "audits/e04j_allocation_direction_v6_verification.json"),
                                "e04j_exact_targets_v8": sha(root / "audits/e04j_exact_targets_v8_verification.json"),
                                "g1_revised_supervision_v9": sha(root / "audits/g1_revised_supervision_v9_verification.json"),
                                "g1_holdout_v10": sha(root / "audits/g1_holdout_v10_verification.json"),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root, args.out)
    print(json.dumps({"status": report["status"], "claims": len(report["claims"]),
                      "completion_status": report["completion_status"]}, indent=2))


if __name__ == "__main__":
    main()
