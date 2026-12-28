"""Audit the 4096-center IEEE response bank as a separate protocol diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator


SCALES = (0.02, 0.01, 0.005, 0.0025)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    with np.load(root / "score_bank.npz", allow_pickle=False) as bank:
        scores, directions, valid = bank["scores"], bank["directions"], bank["valid"]
    if scores.shape != (4096, 4, 8) or not valid.all() or not np.isfinite(scores).all():
        raise ValueError("incomplete 4096-center bank")
    rows = []
    d, half, eps = directions.shape[-1], len(scores) // 2, np.finfo(float).eps
    for index, scale in enumerate(SCALES):
        moment = np.einsum("nk,nki,nkj->ij", scores[:, index], directions, directions) / len(scores)
        projected, _, _ = project_response_operator(moment)
        _, rank, _ = extract_dominant_response_subspace(projected)
        half_projectors = []
        for part in (slice(0, half), slice(half, None)):
            half_moment = np.einsum("nk,nki,nkj->ij", scores[part, index], directions[part], directions[part]) / half
            _, _, vectors = project_response_operator(half_moment)
            half_projectors.append(vectors[:, :rank] @ vectors[:, :rank].T)
        raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
        raw = scores[:, index]
        tau_r, tau_c = d * raw[:, :4].mean(1), d * raw[:, 4:].mean(1)
        normalizer = float(np.mean(np.r_[tau_r, tau_c]))
        rho_r, rho_c = tau_r / (tau_r + normalizer), tau_c / (tau_c + normalizer)
        disagreement = float(np.mean((rho_r - rho_c) ** 2))
        signal = max(float(np.var((rho_r + rho_c) / 2)) - disagreement / 2, 0.0)
        rows.append({"scale": scale, "rank": rank,
                     "E_proj": float(np.linalg.norm(projected - raw_operator) /
                                      (np.linalg.norm(raw_operator) + 100 * eps)),
                     "Q_sub": float(np.trace(half_projectors[0] @ half_projectors[1]) / rank),
                     "S_rho": float(np.sqrt(signal / (disagreement / 2 + 100 * eps))),
                     "Q_int": float(1 - np.mean(np.abs(rho_r - rho_c))),
                     "coverage": float(valid[:, index].all(1).mean())})
    report = {"status": "IEEE_V3_4096_CENTER_GATE_DIAGNOSTIC_COMPLETE_NOT_CERTIFIED",
              "centers": 4096, "rows": rows, "test_data_used": False,
              "thresholds_unchanged": True, "paper_faithful_result": False,
              "score_bank_sha256": sha(root / "score_bank.npz"),
              "score_report_sha256": sha(root / "score_report.json"),
              "claim_boundary": "Separate 4096 train-only response-bank diagnostic. Center expansion improves Q_sub relative to v2 but remains far below the fixed threshold; no model training is authorized by this failed gate."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({"status": report["status"], "centers": report["centers"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
