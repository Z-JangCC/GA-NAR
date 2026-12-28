"""Replay the stable-rank4 projector and exact train-only target arithmetic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.build_gypj_stable_rank4_v25_targets import (
    LOCK, OUTPUT, EXACT_RANK5, directions_for, projector_for,
)


def audit(output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads(LOCK.read_text())
    summary = json.loads((OUTPUT / "summary.json").read_text())
    raw, centers, _, _, _, dataset, _, _ = system_arrays("ieee118_acpf")
    if (lock["status"] != "LOCKED_GYPJ_IEEE_STABLE_RANK4_EXACT_TARGETS_V25" or
            summary["status"] != "PASS_GYPJ_IEEE_STABLE_RANK4_V25_TARGETS_READY" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["physical_projector"] !=
            sha(OUTPUT / "physical_projector.npz")):
        raise ValueError("stable-rank4 source differs")
    with np.load(OUTPUT / "physical_projector.npz", allow_pickle=False) as saved:
        physical = saved["projector"].copy()
        source_ids = saved["source_center_indices"].astype(int)
    with np.load(EXACT_RANK5, allow_pickle=False) as saved:
        target_ids = saved["center_indices"].astype(int)
        rho = saved["rho"].copy()
        reference_total = float(saved["rho_normalizer"]) * rho / (1 - rho)
    if (abs(float(np.trace(physical)) - 4) > 1e-8 or
            np.intersect1d(source_ids, target_ids).size or
            not np.isin(source_ids, raw["train"]).all() or
            not np.isin(target_ids, raw["train"]).all() or
            np.intersect1d(target_ids, raw["val"]).size or
            np.intersect1d(target_ids, raw["test"]).size):
        raise ValueError("stable-rank4 rank/center isolation differs")
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    state = np.empty(181, dtype=np.float64)
    state[retained] = raw["z"][target_ids[0]]
    state[removed] = raw["fixed_output_values"]
    probes = np.sqrt(99) * np.eye(99)
    system = make_system("ieee118_acpf")
    rows = []
    for slot in ("physical", "0", "1", "2"):
        file = OUTPUT / slot / "targets.npz"
        report = json.loads((file.parent / "summary.json").read_text())
        if report["source_hashes"]["targets"] != sha(file):
            raise ValueError(f"stable-rank4 target hash differs: {slot}")
        with np.load(file, allow_pickle=False) as saved:
            saved_ids, saved_centers = saved["center_indices"], saved["centers"]
            saved_rho, pi, projector = saved["rho"], saved["pi"], saved["projector"]
            scores, total = saved["directional_frobenius_scores"], saved["total_response"]
        if (not np.array_equal(saved_ids, target_ids) or
                not np.array_equal(saved_centers, centers) or
                not np.array_equal(saved_rho, rho) or
                not np.allclose(projector, projector_for(slot, physical), atol=1e-12) or
                abs(float(np.trace(projector)) - 4) > 1e-8):
            raise ValueError(f"stable-rank4 target alignment differs: {slot}")
        reconstructed_total = scores.sum(axis=1)
        reconstructed_pi = np.stack((scores[:, :4].sum(axis=1) / reconstructed_total,
                                     scores[:, 4:].sum(axis=1) / reconstructed_total), axis=1)
        pi_error = float(np.max(np.abs(pi - reconstructed_pi)))
        total_error = float(np.max(np.abs(total - reconstructed_total)))
        trace_error = float(np.max(np.abs(total - reference_total) /
                                   (np.abs(reference_total) + 1e-12)))
        first_direction = directions_for(projector)[0]
        response, valid = response_scores_v2(system, state, centers[0],
                                             raw["q_scale"], raw["z_scale"],
                                             retained, first_direction, .02, probes)
        spot_error = abs(float(np.mean(response)) - float(scores[0, 0]))
        if not valid or max(pi_error, total_error, spot_error) > 1e-10 or trace_error > 1e-6:
            raise ValueError(f"stable-rank4 response replay differs: {slot}")
        rows.append({"slot": slot, "pi_max_abs_error": pi_error,
                     "total_max_abs_error": total_error,
                     "response_spot_abs_error": spot_error,
                     "max_relative_total_trace_error": trace_error,
                     "targets_sha256": sha(file)})
    result = {"status": "PASS_GYPJ_STABLE_RANK4_V25_TARGET_REPLAY",
              "banks": len(rows), "rows": rows,
              "max_response_spot_abs_error": max(row["response_spot_abs_error"] for row in rows),
              "source_and_target_centers_disjoint": True,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK),
                                "summary": sha(OUTPUT / "summary.json"),
                                "projector": sha(OUTPUT / "physical_projector.npz"),
                                "rank5_reference": sha(EXACT_RANK5),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "banks", "max_response_spot_abs_error")}, indent=2))


if __name__ == "__main__":
    main()
