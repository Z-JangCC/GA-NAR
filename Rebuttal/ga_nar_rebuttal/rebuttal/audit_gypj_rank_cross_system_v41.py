"""Bind rank provenance and complete GypJ cross-system control outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import project_response_operator
from rebuttal.run_e06_joint_operator import ROOT, sha

V37 = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_TRACE_GATE_V37/global_exact_bank.npz"
GATES = {
    "nonlinear_heat_fem": ROOT / "rebuttal_runs/LRKZ_OTHER_SYSTEMS_GATE_V50/nonlinear_heat_fem/summary.json",
    "kuramoto64": ROOT / "rebuttal_runs/LRKZ_OTHER_SYSTEMS_GATE_V50/kuramoto64/summary.json",
}
BANKS = {
    "nonlinear_heat_fem": lambda bank: ROOT / f"rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1/{bank}/physics_true/targets.npz",
    "kuramoto64": lambda bank: ROOT / f"rebuttal_runs/ABOK_Q2_KURAMOTO_MAINSTYLE_TARGETS_V1/kuramoto64/{bank}/targets.npz",
}
REPLAYS = {
    "nonlinear_heat_fem": ROOT / "audits/gypj_heat_rank3_fno_v39_replay.json",
    "kuramoto64": ROOT / "audits/gypj_kuramoto_rank1_deeponet_v40_replay.json",
}


def spectrum(path: Path):
    with np.load(path, allow_pickle=False) as saved:
        directions = saved["directions"].astype(np.float64)
        raw = saved["raw_scores"].astype(np.float64)
    scores = raw.mean(axis=-1) if raw.ndim == 3 else raw
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions,
                       optimize=True) / len(directions)
    return project_response_operator(moment)[1]


def mass_rank(eigenvalues: np.ndarray, mass: float):
    return int(np.searchsorted(np.cumsum(eigenvalues), mass * eigenvalues.sum()) + 1)


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    old_ieee_path = ROOT / "data_store/geometry/ieee118_acpf_v2/geometry.json"
    old_ieee = json.loads(old_ieee_path.read_text())
    old_eigenvalues = np.asarray(old_ieee["eigenvalues"], dtype=float)
    ieee_eigenvalues = spectrum(V37)
    if (old_ieee["rank"] != 10 or mass_rank(old_eigenvalues, .9) != 10 or
            mass_rank(old_eigenvalues, .8) != 7 or mass_rank(ieee_eigenvalues, .8) != 4):
        raise ValueError("IEEE old/new rank computation differs")
    rows = {}
    sources = {str(old_ieee_path.relative_to(ROOT)): sha(old_ieee_path),
               str(V37.relative_to(ROOT)): sha(V37)}
    for system, gate_path in GATES.items():
        gate = json.loads(gate_path.read_text())
        global_path = gate_path.with_name("global_bank.npz")
        replay_path = REPLAYS[system]
        replay = json.loads(replay_path.read_text())
        expected_rank = 3 if system == "nonlinear_heat_fem" else 1
        expected_replay = ("PASS_GYPJ_HEAT_RANK3_FNO_V39_INDEPENDENT_REPLAY" if system == "nonlinear_heat_fem"
                           else "PASS_GYPJ_KURAMOTO_RANK1_V40_INDEPENDENT_REPLAY")
        eigvals = spectrum(global_path)
        projector = np.asarray(gate["projector"], dtype=float)
        if (gate["status"] != "LRKZ_V50_REVISED_NUMERIC_GATE_PASS" or
                gate["rank"] != expected_rank or not gate["all_numeric_pass"] or
                replay["status"] != expected_replay or not replay["all_modes_and_seeds_reported"] or
                len(replay["rows"]) != 12 or mass_rank(eigvals, .8) != expected_rank):
            raise ValueError(f"{system} V50/V39/V40 source differs")
        banks = []
        for bank in (101, 202, 303):
            path = BANKS[system](bank)
            with np.load(path, allow_pickle=False) as saved:
                prior = saved["projector"].astype(float)
                pi = saved["pi"].astype(float)
            rank = int(round(float(np.trace(prior))))
            banks.append({"bank": bank, "old_rank": rank,
                          "normalized_overlap_with_new": float(np.trace(prior @ projector) / min(rank, expected_rank)),
                          "old_physical_pi_sd": float(np.std(pi[:, 0], ddof=1))})
            sources[str(path.relative_to(ROOT))] = sha(path)
        rows[system] = {"new_rank_80pct": mass_rank(eigvals, .8),
                        "new_rank_90pct": mass_rank(eigvals, .9),
                        "new_q_sub": gate["values"]["Q_sub"],
                        "new_eigengap": gate["values"]["g_R"],
                        "old_banks": banks,
                        "means": replay["means"],
                        "physical_win_counts": replay["physical_win_counts"]}
        for path in (gate_path, global_path, replay_path):
            sources[str(path.relative_to(ROOT))] = sha(path)
    v38_path = ROOT / "audits/gypj_ieee_rank10_complete_trace_gate_v38_replay.json"
    v38 = json.loads(v38_path.read_text())
    if (v38["status"] != "PASS_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38_NEGATIVE_REPLAY" or
            v38["passes"]["Q_sub"] or v38["free_mass_selected_rank"] != 8):
        raise ValueError("V38 submitted rank-10 negative control differs")
    sources[str(v38_path.relative_to(ROOT))] = sha(v38_path)
    result = {"status": "PASS_GYPJ_V41_RANK_AND_CROSS_SYSTEM_EVIDENCE_BOUND",
              "ieee118_acpf": {"old_rank_80pct": 7, "old_rank_90pct": 10,
                                  "new_rank_80pct": mass_rank(ieee_eigenvalues, .8),
                                  "new_rank_90pct": mass_rank(ieee_eigenvalues, .9),
                                  "submitted_rank10_q_sub": v38["values"]["Q_sub"],
                                  "submitted_rank10_source_overlap": v38["source_projector_overlap"]},
              "systems": rows, "source_hashes": sources,
              "submitted_appendix_j_certified": False,
              "cross_system_near_universal_advantage_supported": False,
              "interpretation_boundary": "Measured rank and backbone-protocol differences explain why old comparisons are weak tests. V39 and V40 do not establish a universal physical allocation advantage: Heat FNO remains mixed and Kuramoto uniform pi is better on MSE."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "ieee118_acpf": result["ieee118_acpf"],
                      "systems": {k: {"new_rank_80pct": v["new_rank_80pct"],
                                      "physical_win_counts": v["physical_win_counts"]}
                                  for k, v in result["systems"].items()}}, indent=2))


if __name__ == "__main__": main()
