"""Verify exact-trace physical descriptors without treating duplicate traces as a gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio
from rebuttal.run_e04j_exact_trace_v7 import orthogonal_frame, sha


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/e04j_exact_trace_orthogonal_v7.json"
    config = json.loads(config_path.read_text())
    folder = root / "rebuttal_runs/E04J_IEEE_EXACT_TRACE_V7"
    summary_path, bank_path = folder / "summary.json", folder / "response_bank.npz"
    summary = json.loads(summary_path.read_text())
    source_path = root / config["source_bank"]
    verification_path = root / config["source_verification"]
    dataset_path = root / config["dataset"]
    if (summary["status"] != "E04J_IEEE_V7_EXACT_TRACE_ORTHOGONAL_PILOT_NOT_CERTIFIED" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["source_bank"] != sha(source_path) or
            summary["source_hashes"]["source_verification"] != sha(verification_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["response_bank"] != sha(bank_path) or
            summary["source_hashes"]["code"] != sha(root / "rebuttal/run_e04j_exact_trace_v7.py") or
            summary["test_data_used"] or summary["full_appendix_j_certified"] or
            summary["centers"] != 32 or summary["rank"] != 5):
        raise ValueError("V7 exact-trace pilot is incomplete or stale")
    with np.load(bank_path, allow_pickle=False) as bank:
        indices, centers, states, projector = (bank[key] for key in
                                               ("center_indices", "centers", "states", "projector"))
        basis_r, basis_c = bank["basis_dominant"], bank["basis_complement"]
        rotations_r, rotations_c = bank["rotations_dominant"], bank["rotations_complement"]
        scores, pi, rho = (bank[key] for key in
                           ("directional_frobenius_scores", "pi_dominant", "rho"))
    with np.load(source_path, allow_pickle=False) as source:
        if (not np.array_equal(indices, source["center_indices"][:32]) or
                not np.array_equal(centers, source["centers"][:32]) or
                not np.array_equal(states, source["states"][:32])):
            raise ValueError("V7 centers differ from the independent V4 bank")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, dataset["train"]).all() or
                np.intersect1d(indices, dataset["val"]).size or
                np.intersect1d(indices, dataset["test"]).size):
            raise ValueError("V7 exact-trace centers are not train-only")
    if (scores.shape != (32, 2, 99) or not np.isfinite(scores).all() or
            pi.shape != (32, 2) or rho.shape != (32, 2) or
            basis_r.shape != (99, 5) or basis_c.shape != (99, 94) or
            not np.allclose(basis_r @ basis_r.T, projector, rtol=0, atol=1e-10) or
            not np.allclose(basis_c @ basis_c.T, np.eye(99) - projector, rtol=0, atol=1e-10)):
        raise ValueError("V7 exact-trace basis or response arrays are invalid")
    tau_r = scores[:, :, :5].sum(axis=-1)
    tau_c = scores[:, :, 5:].sum(axis=-1)
    expected_pi = tau_r / (tau_r + tau_c)
    tau = tau_r + tau_c
    expected_rho = tau / (tau + tau.mean())
    if (not np.allclose(pi, expected_pi, rtol=0, atol=1e-12) or
            not np.allclose(rho, expected_rho, rtol=0, atol=1e-12) or
            not np.isclose(signal_ratio(pi[:, 0], pi[:, 1]), summary["S_pi"],
                           rtol=0, atol=1e-7)):
        raise ValueError("V7 rho/pi descriptors differ from exact response scores")
    direction = orthogonal_frame(basis_r, rotations_r[0, 0])[0]
    exact_probes = np.sqrt(99) * np.eye(99)
    random_matrix = np.random.default_rng(20261119).normal(size=(99, 99))
    rotated_probes = np.sqrt(99) * np.linalg.qr(random_matrix)[0].T
    with threadpool_limits(limits=1):
        model = make_system("ieee118_acpf")
        direct, direct_ok = response_scores_v2(model, states[0], centers[0],
                                                q_scale, z_scale, retained,
                                                direction, .02, exact_probes)
        rotated, rotated_ok = response_scores_v2(model, states[0], centers[0],
                                                  q_scale, z_scale, retained,
                                                  direction, .02, rotated_probes)
    if not direct_ok or not rotated_ok:
        raise ValueError("V7 physical Frobenius spot check failed")
    direct_error = float(abs(np.mean(direct) - scores[0, 0, 0]))
    trace_invariance_error = float(abs(np.mean(direct) - np.mean(rotated)))
    if direct_error > 1e-10 or trace_invariance_error > 1e-10:
        raise ValueError("V7 exact Frobenius trace or orthogonal invariance failed")
    pi_range = float(pi.mean(axis=1).max() - pi.mean(axis=1).min())
    pi_sd = float(np.std(pi.mean(axis=1), ddof=1))
    pi_ab_max = float(np.max(np.abs(pi[:, 0] - pi[:, 1])))
    if pi_sd <= 0 or pi_ab_max > 1e-6:
        raise ValueError("V7 local allocation variation or frame invariance is invalid")
    report = {"status": "PASS_E04J_IEEE_V7_EXACT_TRACE_VIABILITY_NOT_GATE",
              "centers": 32, "rank": 5,
              "pi_dominant_between_center_sd": pi_sd,
              "pi_dominant_between_center_range": pi_range,
              "pi_AB_max_abs_difference": pi_ab_max,
              "physical_spot_abs_error": direct_error,
              "orthogonal_probe_trace_invariance_abs_error": trace_invariance_error,
              "reported_S_pi": summary["S_pi"],
              "reported_S_pi_gate_interpretable": False,
              "reason_S_pi_not_gate_interpretable": "Two full orthonormal frames estimate the same deterministic Frobenius trace; A/B disagreement is nearly zero by construction, so the submitted stochastic-probe signal ratio has a degenerate denominator.",
              "test_data_used": False, "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "summary": sha(summary_path),
                                "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Train-only exact-trace physical descriptor viability, projector-basis verification and two direct physical trace spot checks. Small but nonzero pi variation is real at these centers; the huge A/B ratio is mathematically non-independent and cannot certify Appendix J."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"],
                      "pi_dominant_between_center_sd": report["pi_dominant_between_center_sd"],
                      "reported_S_pi_gate_interpretable": report["reported_S_pi_gate_interpretable"]}, indent=2))


if __name__ == "__main__":
    main()
