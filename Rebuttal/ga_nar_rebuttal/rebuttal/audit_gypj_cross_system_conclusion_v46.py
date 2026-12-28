"""Bind revised IEEE, Heat and Kuramoto outcomes without pooling protocols."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, sha

SOURCES = {
    "ieee_v25": ROOT / "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_EVAL_V25/summary.json",
    "ieee_v26": ROOT / "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_CONFIRM_EVAL_V26/summary.json",
    "heat_v39": ROOT / "audits/gypj_heat_rank3_fno_v39_replay.json",
    "heat_v42": ROOT / "audits/gypj_heat_rank3_fno_v42_replay.json",
    "heat_v44": ROOT / "audits/gypj_heat_rank3_fno_v44_replay.json",
    "kuramoto_v40": ROOT / "audits/gypj_kuramoto_rank1_deeponet_v40_replay.json",
    "kuramoto_v43": ROOT / "audits/gypj_kuramoto_rank1_deeponet_v43_replay.json",
    "kuramoto_v45": ROOT / "audits/gypj_kuramoto_rank1_v45_replay.json",
    "pinn_capacity": ROOT / "audits/gypj_pinn_capacity_control_v34_holdout.json",
    "heat_mechanism": ROOT / "audits/gypj_heat_scale_v42_mechanism.json",
    "rank_provenance": ROOT / "audits/gypj_rank_and_cross_system_v41.json",
}


def compare(rows: list[dict], physical: str, other: str, metric: str):
    by = {(r["variant"], r["seed"]): r for r in rows}
    return sum(by[(physical, seed)][metric] < by[(other, seed)][metric] for seed in (0, 1, 2))


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    data = {key: json.loads(path.read_text()) for key, path in SOURCES.items()}
    expected = {"heat_v39": "PASS_GYPJ_HEAT_RANK3_FNO_V39_INDEPENDENT_REPLAY",
                "heat_v42": "PASS_GYPJ_HEAT_RANK3_FNO_V42_INDEPENDENT_REPLAY",
                "heat_v44": "PASS_GYPJ_HEAT_RANK3_FNO_V44_INDEPENDENT_CONFIRMATION_REPLAY",
                "kuramoto_v40": "PASS_GYPJ_KURAMOTO_RANK1_V40_INDEPENDENT_REPLAY",
                "kuramoto_v43": "PASS_GYPJ_KURAMOTO_RANK1_V43_INDEPENDENT_REPLAY",
                "kuramoto_v45": "PASS_GYPJ_KURAMOTO_RANK1_V45_INDEPENDENT_CONFIRMATION_REPLAY"}
    if any(data[key]["status"] != value for key, value in expected.items()):
        raise ValueError("cross-system replay status differs")
    rows = {}
    for key in expected:
        result = data[key]
        if len(result["rows"]) != 12:
            raise ValueError(f"{key} lacks a complete four-arm matrix")
        measured = {other: {metric: compare(result["rows"], "physical", other, metric)
                            for metric in ("mse", "residual")}
                    for other in ("original", "rank_matched_random", "physical_projector_uniform_pi")}
        if measured != result["physical_win_counts"]:
            raise ValueError(f"{key} win counts do not replay")
        rows[key] = {"means": result["means"], "physical_win_counts": measured,
                     "same_frozen_confirmation": bool(result.get("same_frozen_v42_models") or
                                                       result.get("same_frozen_v43_models"))}
    for key in ("ieee_v25", "ieee_v26"):
        if data[key]["status"] not in ("GYPJ_STABLE_RANK4_V25_HOLDOUT_EVALUATED_EXPLORATORY",
                                       "GYPJ_STABLE_RANK4_V26_FROZEN_CONFIRMATION_EVALUATED"):
            raise ValueError("IEEE positive source differs")
    for key in ("heat_v42", "heat_v44"):
        if rows[key]["physical_win_counts"]["rank_matched_random"]["mse"] != 3 or \
           rows[key]["physical_win_counts"]["physical_projector_uniform_pi"]["mse"] != 3:
            raise ValueError("Heat stronger-scale result differs")
    for key in ("kuramoto_v43", "kuramoto_v45"):
        if rows[key]["physical_win_counts"]["rank_matched_random"]["mse"] != 3 or \
           rows[key]["physical_win_counts"]["physical_projector_uniform_pi"]["mse"] >= 2:
            raise ValueError("Kuramoto direction/allocation boundary differs")
    if (data["pinn_capacity"]["physical_vs_capacity_mse_wins_per_holdout"] != [2, 1] or
            data["heat_mechanism"]["status"] != "PASS_GYPJ_HEAT_V42_VALIDATION_MODULATION_AUDIT" or
            data["rank_provenance"]["status"] != "PASS_GYPJ_V41_RANK_AND_CROSS_SYSTEM_EVIDENCE_BOUND"):
        raise ValueError("capacity or geometry mechanism boundary differs")
    report = {
        "status": "PASS_GYPJ_V46_REVISED_CROSS_SYSTEM_RESULTS_WITH_LIMITATIONS",
        "protocols": rows,
        "heat_v42_v44_physical_mse_wins_vs_random": [3, 3],
        "heat_v42_v44_physical_mse_wins_vs_uniform": [3, 3],
        "kuramoto_v43_v45_physical_mse_wins_vs_random": [3, 3],
        "kuramoto_v43_v45_physical_mse_wins_vs_uniform": [0, 1],
        "different_backbone_and_hyperparameter_protocols": True,
        "two_holdouts_reuse_same_trained_seeds": True,
        "submitted_final_method_supported": False,
        "near_universal_full_allocation_advantage_supported": False,
        "system_only_explanation_supported": False,
        "source_hashes": {key: sha(path) for key, path in SOURCES.items()},
        "claim_boundary": "Revised Heat and Kuramoto physical directions yield repeatable gains versus matched random controls. Heat V39 remains adverse; Kuramoto physical pi loses to same-projector uniform pi. The submitted final GA-NAR and a purely system-intrinsic explanation are unsupported.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.out.resolve())
    print(json.dumps({k: result[k] for k in
                      ("status", "heat_v42_v44_physical_mse_wins_vs_random",
                       "kuramoto_v43_v45_physical_mse_wins_vs_uniform",
                       "near_universal_full_allocation_advantage_supported")}, indent=2))


if __name__ == "__main__": main()
