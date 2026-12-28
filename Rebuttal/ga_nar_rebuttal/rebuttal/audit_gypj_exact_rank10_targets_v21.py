"""Independently replay rank-10 target arithmetic and physical response spots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.build_e06_ieee_exact_rank10_v21_targets import (
    LOCK, OUTPUT, EXACT_RANK5, basis_directions, projector_for,
)


def audit(output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads(LOCK.read_text())
    summary = json.loads((OUTPUT / "summary.json").read_text())
    raw, centers, _, _, physical, dataset, _, _ = system_arrays("ieee118_acpf")
    if (lock["status"] != "LOCKED_GYPJ_IEEE_EXACT_RANK10_TARGETS_V21" or
            summary["status"] != "PASS_GYPJ_IEEE_EXACT_RANK10_V21_TARGETS_READY" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset)):
        raise ValueError("rank-10 target provenance differs")
    with np.load(EXACT_RANK5, allow_pickle=False) as saved:
        ids, rho = saved["center_indices"], saved["rho"]
        old_total = float(saved["rho_normalizer"]) * rho / (1 - rho)
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    state = np.empty(181, dtype=np.float64)
    state[retained] = raw["z"][ids[0]]
    state[removed] = raw["fixed_output_values"]
    probes = np.sqrt(99) * np.eye(99)
    system = make_system("ieee118_acpf")
    rows = []
    for slot in ("physical", "0", "1", "2"):
        file = OUTPUT / slot / "targets.npz"
        report = json.loads((file.parent / "summary.json").read_text())
        if report["source_hashes"]["targets"] != sha(file):
            raise ValueError(f"rank-10 target hash differs: {slot}")
        with np.load(file, allow_pickle=False) as saved:
            saved_ids, saved_centers = saved["center_indices"], saved["centers"]
            saved_rho, pi, projector = saved["rho"], saved["pi"], saved["projector"]
            scores, total = saved["directional_frobenius_scores"], saved["total_response"]
        if (not np.array_equal(saved_ids, ids) or not np.array_equal(saved_centers, centers) or
                not np.array_equal(saved_rho, rho) or
                not np.allclose(projector, projector_for(slot, physical), atol=1e-12) or
                abs(float(np.trace(projector)) - 10) > 1e-8 or
                not np.isin(ids, raw["train"]).all() or
                np.intersect1d(ids, raw["val"]).size or np.intersect1d(ids, raw["test"]).size):
            raise ValueError(f"rank-10 target input/projector differs: {slot}")
        reconstructed_total = scores.sum(axis=1)
        reconstructed_pi = np.stack((scores[:, :10].sum(axis=1) / reconstructed_total,
                                     scores[:, 10:].sum(axis=1) / reconstructed_total), axis=1)
        pi_error = float(np.max(np.abs(pi - reconstructed_pi)))
        total_error = float(np.max(np.abs(total - reconstructed_total)))
        trace_relative_error = float(np.max(np.abs(total - old_total) / (np.abs(old_total) + 1e-12)))
        first_direction = basis_directions(projector)[0]
        response, okay = response_scores_v2(system, state, centers[0],
                                            raw["q_scale"], raw["z_scale"], retained,
                                            first_direction, .02, probes)
        spot_error = abs(float(np.mean(response)) - float(scores[0, 0]))
        if not okay or max(pi_error, total_error, spot_error) > 1e-10 or trace_relative_error > 1e-6:
            raise ValueError(f"rank-10 response/target replay differs: {slot}")
        rows.append({"slot": slot, "pi_max_abs_error": pi_error,
                     "total_max_abs_error": total_error,
                     "physical_response_spot_abs_error": spot_error,
                     "max_relative_total_trace_difference": trace_relative_error,
                     "targets_sha256": sha(file)})
    audit = {"status": "PASS_GYPJ_IEEE_EXACT_RANK10_V21_TARGET_REPLAY",
             "banks": len(rows), "rows": rows,
             "max_physical_spot_abs_error": max(row["physical_response_spot_abs_error"] for row in rows),
             "test_or_holdout_used_for_selection": False,
             "submitted_appendix_j_certified": False,
             "source_hashes": {"lock": sha(LOCK), "summary": sha(OUTPUT / "summary.json"),
                               "rank5_reference": sha(EXACT_RANK5),
                               "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "banks", "max_physical_spot_abs_error")}, indent=2))


if __name__ == "__main__":
    main()
