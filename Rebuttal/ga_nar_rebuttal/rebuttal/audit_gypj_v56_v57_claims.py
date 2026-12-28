"""Bind new GypJ holdouts to their narrow, reproducible claim scope."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, sha

FILES = {
    "ieee": ROOT / "audits/gypj_three_system_v56_ieee118_acpf_replay.json",
    "heat": ROOT / "audits/gypj_three_system_v56_nonlinear_heat_fem_replay.json",
    "kuramoto": ROOT / "audits/gypj_three_system_v56_kuramoto64_replay.json",
    "pinn": ROOT / "audits/gypj_pinn_v57_replay.json",
    "v55": ROOT / "audits/gypj_centered_pi_v55_claim_audit.json",
    "v34": ROOT / "audits/gypj_pinn_capacity_control_v34_holdout.json",
    "rank10": ROOT / "audits/gypj_ieee_rank10_complete_trace_gate_v38_replay.json",
    "v56_config": ROOT / "configs/gypj_three_system_frozen_confirm_v56.json",
    "v56_lock": ROOT / "configs/gypj_three_system_frozen_confirm_locked_v56.json",
    "v57_config": ROOT / "configs/gypj_pinn_frozen_confirm_v57.json",
    "v57_lock": ROOT / "configs/gypj_pinn_frozen_confirm_locked_v57.json",
}
MAPPING = {
    "ieee": ("physical_exact4", "random_exact4", 9),
    "heat": ("physical", "rank_matched_random", 12),
    "kuramoto": ("physical", "rank_matched_random", 15),
    "pinn": ("physical_exact5", "random_exact5", 12),
}


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    sources = {key: json.loads(path.read_text()) for key, path in FILES.items()}
    rows = {}
    for name, (physical, random, jobs) in MAPPING.items():
        data = sources[name]
        if (data["status"] != ("PASS_GYPJ_PINN_V57_ALL_ARMS_INDEPENDENT_REPLAY"
                              if name == "pinn" else
                              "PASS_GYPJ_V56_ALL_ARMS_INDEPENDENT_REPLAY") or
                data["jobs"] != jobs or data["max_replay_error"] > 2e-8 or
                data["source_hashes"]["config"] != sha(FILES["v57_config" if name == "pinn" else "v56_config"]) or
                data["source_hashes"]["lock"] != sha(FILES["v57_lock" if name == "pinn" else "v56_lock"]) or
                not data["physical_paired_wins"]["original"]["mse"] == 3):
            raise ValueError(f"GypJ {name} confirmation contract differs")
        means, wins = data["means"], data["physical_paired_wins"]
        if not all(means[physical]["mse"] < means[other]["mse"] and
                   wins[other]["mse"] >= 2 for other in ("original", random)):
            raise ValueError(f"GypJ {name} primary comparison did not confirm")
        rows[name] = {
            "original_mse": means["original"]["mse"],
            "physical_mse": means[physical]["mse"],
            "random_mse": means[random]["mse"],
            "physical_mean_residual": means[physical]["residual"],
            "physical_relative_gain_vs_original_pct":
                100 * (means["original"]["mse"] - means[physical]["mse"]) /
                means["original"]["mse"],
            "physical_relative_gain_vs_random_pct":
                100 * (means[random]["mse"] - means[physical]["mse"]) /
                means[random]["mse"],
            "physical_mse_wins_vs_original": wins["original"]["mse"],
            "physical_mse_wins_vs_random": wins[random]["mse"],
            "physical_residual_wins_vs_random": wins[random]["residual"],
            "prospective_rule_pass": data.get("prospective_primary_rule_pass",
                                              data.get("prospective_complete_capacity_rule_pass")),
        }
        if not rows[name]["prospective_rule_pass"]:
            raise ValueError(f"GypJ {name} locked rule failed")
    v55, v34, rank10 = sources["v55"], sources["v34"], sources["rank10"]
    kuramoto = sources["kuramoto"]
    pinn = sources["pinn"]
    if (v55["prelocked_v53_success_criterion_met"] or
            v55["physical_allocation_mechanism_established"] or
            kuramoto["means"]["physical"]["mse"] <
            kuramoto["means"]["physical_projector_uniform_target"]["mse"] or
            kuramoto["physical_paired_wins"]["physical_projector_uniform_target"]["mse"] != 0 or
            v34["physical_vs_capacity_mse_wins_per_holdout"] != [2, 1] or
            pinn["physical_paired_wins"]["capacity_matched_no_geometry"]["residual"] != 0 or
            rank10["passes"]["Q_sub"] or rank10["original_appendix_j_certified"]):
        raise ValueError("GypJ adverse mechanism/capacity/submitted-method outcome differs")
    rows["pinn"].update({
        "capacity_no_geometry_mse": pinn["means"]["capacity_matched_no_geometry"]["mse"],
        "physical_mse_wins_vs_capacity_no_geometry":
            pinn["physical_paired_wins"]["capacity_matched_no_geometry"]["mse"],
        "physical_residual_wins_vs_capacity_no_geometry": 0,
        "prior_holdout_capacity_mse_wins": [2, 1],
    })
    result = {
        "status": "PASS_GYPJ_V56_V57_REVISED_PRIMARY_CONFIRMATION_WITH_OPEN_FINAL_METHOD",
        "new_holdout_rows": rows,
        "new_frozen_model_evaluations": 48,
        "trained_seeds_per_protocol": 3,
        "new_independent_training_seeds": 0,
        "new_holdouts_reuse_frozen_checkpoints": True,
        "same_backbone_primary_comparisons_confirmed": True,
        "kuramoto_full_allocation_mechanism_established": False,
        "pinn_stable_capacity_and_residual_advantage_established": False,
        "submitted_rank10_q_sub": rank10["values"]["Q_sub"],
        "submitted_final_ga_nar_certified": False,
        "cross_backbone_sota_ranking_established": False,
        "source_hashes": {key: sha(path) for key, path in FILES.items()},
        "claim_scope": "Third fresh physical holdout confirms revised same-backbone prediction gains against original and matched random in IEEE/Heat/Kuramoto and an independent PINN series. The same trained seeds are reused. Kuramoto attribution controls, PINN capacity/residual history, and submitted rank-10 gate remain adverse or unresolved."
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "new_frozen_model_evaluations",
                       "same_backbone_primary_comparisons_confirmed",
                       "submitted_final_ga_nar_certified")}, indent=2))


if __name__ == "__main__":
    main()
