"""Audit fixed-projector local state variation in train-only exact-trace banks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
RANKS = {"ieee118_acpf": 4, "kuramoto64": 1, "nonlinear_heat_fem": 3}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_stats(first: np.ndarray, second: np.ndarray) -> dict:
    mean = (first + second) / 2
    disagreement_variance = float(np.mean((first - second) ** 2) / 2)
    signal_variance = max(float(np.var(mean, ddof=0)) - disagreement_variance / 2, 0.0)
    signal_noise = np.sqrt(signal_variance) / (
        np.sqrt(disagreement_variance / 2) + 100 * np.finfo(np.float64).eps
    )
    return {
        "mean": float(np.mean(mean)),
        "between_center_sd": float(np.std(mean, ddof=1)),
        "basis_split_rmse": float(np.sqrt(np.mean((first - second) ** 2))),
        "state_signal_to_basis_disagreement": float(signal_noise),
        "center_q10": float(np.quantile(mean, .1)),
        "center_q90": float(np.quantile(mean, .9)),
    }


def audit(root: Path) -> dict:
    verification_path = root / "audits/lrkz_exact_response_trace_v97_verification.json"
    verification = json.loads(verification_path.read_text())
    if verification["status"] != "PASS_LRKZ_V97_EXACT_TRAIN_TRACE_TARGET_REPLAY":
        raise ValueError("V97 source verification is not passed")
    rows = []
    for system in SYSTEMS:
        path = root / "rebuttal_runs/LRKZ_EXACT_TRACE_TARGETS_V97" / system / "targets.npz"
        summary_path = path.with_name("summary.json")
        summary = json.loads(summary_path.read_text())
        if (summary["source_hashes"]["targets"] != sha256(path) or
                not summary["target_reliability_gate_pass"] or
                summary["test_or_supervised_validation_targets_used"]):
            raise ValueError(f"V97 source bank or train-only scope invalid: {system}")
        with np.load(path, allow_pickle=False) as bank:
            all_scores = bank["response_scores"]
            scores = all_scores[0]
            rho = bank["rho"]
            pi = bank["pi"][0, :, 0]
            centers = bank["centers"]
            indices = bank["center_indices"]
        rank = RANKS[system]
        basis_total = all_scores.sum(axis=-1).mean(axis=0)
        total = basis_total.mean(axis=0)
        rho_basis = basis_total / (basis_total + total.mean())
        pi_basis = scores[:, :, :rank].sum(axis=-1) / scores.sum(axis=-1)
        if (not np.allclose(total / (total + total.mean()), rho, atol=1e-10) or
                not np.allclose(pi_basis.mean(axis=0), pi, atol=1e-10)):
            raise ValueError(f"V97 target reconstruction failed: {system}")
        physical_scores = scores.mean(axis=0)
        physical_branch_total = physical_scores[:, :rank].sum(axis=1)
        reconstructed_branch_total = (
            total.mean() * rho / (1 - rho) * pi
        )
        branch_closure_error = float(
            np.sqrt(np.mean((physical_branch_total - reconstructed_branch_total) ** 2))
            / np.sqrt(np.mean(physical_branch_total ** 2))
        )
        rows.append({
            "system": system, "rank": rank, "response_scale": .02,
            "train_center_count": len(indices), "input_dimension": centers.shape[1],
            "rho": state_stats(*rho_basis),
            "pi_dominant": state_stats(*pi_basis),
            "dominant_branch_total_closure_relative_rmse": branch_closure_error,
            "source_bank_sha256": sha256(path),
            "source_summary_sha256": sha256(summary_path),
        })
    return {
        "status": "PASS_LRKZ_V110_FIXED_PROJECTOR_EXACT_LOCAL_STATE_AUDIT",
        "scope": "Train centers and complete orthonormal direction/output-trace bases. Pi uses physical projector index 0; rho follows the V97 generator's mean response over four projectors. This audits target repeatability and between-center variation, not the original or revised full Appendix J gate or test-time descriptor accuracy.",
        "source_verification_sha256": sha256(verification_path),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"])
    for row in result["rows"]:
        print(row["system"], row["rho"], row["pi_dominant"])


if __name__ == "__main__":
    main()
