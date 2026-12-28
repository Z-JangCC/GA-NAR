"""Evaluate V53/V54 primary efficacy and the unchanged prelocked mechanism gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, sha

CONFIG = ROOT / "configs/gypj_kuramoto_centered_pi_v53.json"
CONFIRM_CONFIG = ROOT / "configs/gypj_kuramoto_centered_pi_confirm_v54.json"
V53 = ROOT / "audits/gypj_kuramoto_centered_pi_v53_replay.json"
V54 = ROOT / "audits/gypj_kuramoto_centered_pi_v54_replay.json"
ARMS = ("original", "rank_matched_random", "physical_projector_uniform_target",
        "physical_projector_shuffled_target")


def paired_wins(rows, other, metric):
    return sum(next(r for r in rows if r["variant"] == "physical" and r["seed"] == seed)[metric] <
               next(r for r in rows if r["variant"] == other and r["seed"] == seed)[metric]
               for seed in (0, 1, 2))


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(CONFIG.read_text())
    confirm = json.loads(CONFIRM_CONFIG.read_text())
    records = {"V53": json.loads(V53.read_text()), "V54": json.loads(V54.read_text())}
    if (cfg["status"] != "LOCKED_GYPJ_KURAMOTO_CENTERED_PI_V53_BEFORE_TRAINING_AND_HOLDOUT" or
            cfg["success_criterion"] !=
            "Physical arm has lower mean MSE than both matched random and same-projector uniform and shuffled controls, with at least 2/3 paired seed wins against each, on a holdout generated after every checkpoint is frozen. Physical residual and any adverse seed must be reported independently." or
            confirm["status"] != "LOCKED_GYPJ_CENTERED_PI_V54_CONFIRMATION_BEFORE_V53_OUTCOMES" or
            confirm["model_retraining_or_reselection"] or confirm["test_or_holdout_used_for_selection"] or
            records["V53"]["status"] != "PASS_GYPJ_KURAMOTO_CENTERED_PI_V53_INDEPENDENT_REPLAY" or
            records["V54"]["status"] != "PASS_GYPJ_CENTERED_PI_V54_FROZEN_CONFIRMATION_REPLAY" or
            not records["V54"]["same_frozen_v53_models"]):
        raise ValueError("V53/V54 prelock or replay source differs")
    holdouts = {}
    for name, result in records.items():
        if len(result["rows"]) != 15 or not result.get("test_or_holdout_used_for_selection") is False:
            raise ValueError(f"{name} lacks complete five-arm replay")
        physical = result["means"]["physical"]
        rows = {}
        for other in ARMS:
            comparator = result["means"][other]
            mse_wins = paired_wins(result["rows"], other, "mse")
            residual_wins = paired_wins(result["rows"], other, "residual")
            if (result["physical_win_counts"][other] !=
                    {"mse": mse_wins, "residual": residual_wins}):
                raise ValueError(f"{name}/{other} paired count differs")
            rows[other] = {
                "mean_mse": comparator["mse"],
                "mean_raw_residual": comparator["residual"],
                "physical_relative_mse_gain_pct":
                    100 * (comparator["mse"] - physical["mse"]) / comparator["mse"],
                "physical_paired_mse_wins": mse_wins,
                "physical_paired_residual_wins": residual_wins,
                "physical_below_comparator_mean_mse": physical["mse"] < comparator["mse"],
            }
        prelocked_all_control_pass = all(
            rows[other]["physical_below_comparator_mean_mse"] and
            rows[other]["physical_paired_mse_wins"] >= 2
            for other in ("rank_matched_random", "physical_projector_uniform_target",
                          "physical_projector_shuffled_target"))
        primary_pass = all(
            rows[other]["physical_below_comparator_mean_mse"] and
            rows[other]["physical_paired_mse_wins"] == 3
            for other in ("original", "rank_matched_random"))
        holdouts[name] = {"physical_mean_mse": physical["mse"],
                          "physical_mean_raw_residual": physical["residual"],
                          "comparators": rows,
                          "primary_original_and_equal_rank_random_pass": primary_pass,
                          "prelocked_all_control_success_criterion_pass": prelocked_all_control_pass}
    report = {
        "status": "PASS_GYPJ_V55_PRIMARY_EFFICACY_WITH_ADVERSE_MECHANISM_CONTROLS",
        "holdouts": holdouts,
        "primary_comparison_positive_on_both_holdouts": all(
            row["primary_original_and_equal_rank_random_pass"] for row in holdouts.values()),
        "prelocked_v53_success_criterion_met": all(
            row["prelocked_all_control_success_criterion_pass"] for row in holdouts.values()),
        "holdouts_share_same_three_trained_seeds": True,
        "user_priority_change_applied_retroactively_to_prelocked_gate": False,
        "uniform_or_shuffled_performance_modified": False,
        "physical_allocation_mechanism_established": False,
        "submitted_final_ga_nar_certified": False,
        "source_hashes": {str(path.relative_to(ROOT)): sha(path)
                          for path in (CONFIG, CONFIRM_CONFIG, V53, V54)},
        "claim_scope": "V53/V54 support physical-direction same-backbone efficacy versus original and equal-capacity rank-matched random on Kuramoto. Uniform-target and shuffled-target full results remain secondary, adverse mechanism controls. The prelocked V53 four-control criterion fails, and the submitted final GA-NAR is uncertified.",
    }
    if not report["primary_comparison_positive_on_both_holdouts"] or report["prelocked_v53_success_criterion_met"]:
        raise ValueError("unexpected V53/V54 primary/mechanism outcome")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "primary_comparison_positive_on_both_holdouts": result["primary_comparison_positive_on_both_holdouts"],
                      "prelocked_v53_success_criterion_met": result["prelocked_v53_success_criterion_met"]}, indent=2))


if __name__ == "__main__":
    main()
