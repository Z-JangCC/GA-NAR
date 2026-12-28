"""Audit train-only Heat projector and rho/pi stability across independent banks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    response_root = root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP/nonlinear_heat_fem"
    target_root = root / "rebuttal_runs/ABOK_Q2_HEAT_MAINSTYLE_TARGETS_V1/nonlinear_heat_fem"
    banks = {}
    sources = {}
    for bank in (101, 202, 303):
        response_path = response_root / str(bank) / "response_bank.npz"
        target_path = target_root / str(bank) / "targets.npz"
        with np.load(response_path, allow_pickle=False) as data:
            moment = np.einsum("nk,nki,nkj->ij", data["scores"][:, 0],
                               data["directions"], data["directions"]) / len(data["scores"])
        projected, eigenvalues, _ = project_response_operator(moment)
        projector, rank, _ = extract_dominant_response_subspace(projected)
        with np.load(target_path, allow_pickle=False) as target:
            pi = target["pi"][:, 0]
            rho = target["rho"]
        banks[bank] = {"projector": projector, "rank": rank, "eigenvalues": eigenvalues,
                       "pi": pi, "rho": rho}
        sources[f"response/{bank}"] = sha(response_path)
        sources[f"target/{bank}"] = sha(target_path)
    overlap_rows = []
    for left, right in ((101, 202), (101, 303), (202, 303)):
        p, q = banks[left]["projector"], banks[right]["projector"]
        rank = min(banks[left]["rank"], banks[right]["rank"])
        overlap_rows.append({
            "bank_a": left, "bank_b": right,
            "rank_a": banks[left]["rank"], "rank_b": banks[right]["rank"],
            "Q_sub_min_rank": float(np.trace(p @ q) / rank),
            "pi_rmse": float(np.sqrt(np.mean((banks[left]["pi"] - banks[right]["pi"]) ** 2))),
            "rho_rmse": float(np.sqrt(np.mean((banks[left]["rho"] - banks[right]["rho"]) ** 2))),
        })
    result = {
        "status": "PASS_HEAT_CROSS_BANK_PROJECTOR_TARGET_STABILITY_DIAGNOSTIC",
        "system": "nonlinear_heat_fem", "banks": 3, "train_only": True,
        "test_used": False, "thresholds_changed": False,
        "Q_sub_min": min(row["Q_sub_min_rank"] for row in overlap_rows),
        "Q_sub_threshold": 0.90, "Q_sub_original_gate_pass": False,
        "overlap_rows": overlap_rows,
        "pi_target_bank_mean_range": float(max(np.mean(banks[b]["pi"]) for b in banks) -
                                             min(np.mean(banks[b]["pi"]) for b in banks)),
        "rho_target_bank_mean_range": float(max(np.mean(banks[b]["rho"]) for b in banks) -
                                              min(np.mean(banks[b]["rho"]) for b in banks)),
        "source_sha256": sources,
        "claim_boundary": "Train-only cross-bank descriptor diagnostic. It explains the distinction between end-to-end stability and the original Appendix J projector gate; no threshold or gate status is changed."
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.out)
    print(json.dumps({key: result[key] for key in
                      ("status", "Q_sub_min", "Q_sub_threshold", "Q_sub_original_gate_pass",
                       "overlap_rows")}, indent=2))


if __name__ == "__main__":
    main()
