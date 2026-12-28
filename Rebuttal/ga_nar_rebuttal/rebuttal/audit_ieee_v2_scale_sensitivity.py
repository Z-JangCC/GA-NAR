"""Audit all frozen IEEE v2 response scales without selecting on test data."""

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


def signal_to_disagreement(first: np.ndarray, second: np.ndarray) -> float:
    mean = (first + second) / 2
    disagreement = float(np.mean((first - second) ** 2))
    signal = max(float(np.var(mean)) - disagreement / 2, 0.0)
    return float(np.sqrt(signal / (disagreement / 2 + 100 * np.finfo(float).eps)))


def audit(geometry: Path, output: Path) -> dict:
    geometry, output = geometry.resolve(), output.resolve()
    score_path = geometry / "score_bank.npz"
    config_path = geometry / "score_config.json"
    config = json.loads(config_path.read_text())
    if tuple(config["candidate_scales"]) != SCALES:
        raise ValueError("candidate scale set changed")
    with np.load(score_path, allow_pickle=False) as bank:
        scores, directions, valid = bank["scores"], bank["directions"], bank["valid"]
    if scores.shape != (1024, 4, 8) or not valid.all() or not np.isfinite(scores).all():
        raise ValueError("incomplete IEEE v2 score bank")
    d, half, eps = directions.shape[-1], len(scores) // 2, np.finfo(float).eps
    rows = []
    for index, scale in enumerate(SCALES):
        moment = np.einsum("nk,nki,nkj->ij", scores[:, index], directions, directions) / len(scores)
        projected, eigenvalues, _ = project_response_operator((moment + moment.T) / 2)
        projector, rank, _ = extract_dominant_response_subspace(projected)
        half_projectors = []
        for part in (slice(0, half), slice(half, None)):
            half_moment = np.einsum("nk,nki,nkj->ij", scores[part, index], directions[part], directions[part]) / half
            _, _, vectors = project_response_operator(half_moment)
            half_projectors.append(vectors[:, :rank] @ vectors[:, :rank].T)
        q_sub = float(np.trace(half_projectors[0] @ half_projectors[1]) / rank)
        raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
        e_proj = float(np.linalg.norm(projected - raw_operator) /
                       (np.linalg.norm(raw_operator) + 100 * eps))
        raw = scores[:, index]
        tau_r = d * raw[:, :4].mean(axis=1)
        tau_c = d * raw[:, 4:].mean(axis=1)
        normalizer = float(np.mean(np.r_[tau_r, tau_c]))
        rho_r = tau_r / (tau_r + normalizer)
        rho_c = tau_c / (tau_c + normalizer)
        s_rho = signal_to_disagreement(rho_r, rho_c)
        rows.append({"scale": scale, "rank": rank, "E_proj": e_proj,
                     "Q_sub": q_sub, "S_rho": s_rho,
                     "Q_int": float(1 - np.mean(np.abs(rho_r - rho_c))),
                     "coverage": float(valid[:, index].all(axis=1).mean()),
                     "passes_E_proj": e_proj <= 0.25,
                     "passes_Q_sub": q_sub >= 0.90,
                     "passes_S_rho": s_rho >= 2.0,
                     "passes_Q_int": float(1 - np.mean(np.abs(rho_r - rho_c))) >= 0.90})
    report = {"status": "ALL_IEEE_V2_CANDIDATE_SCALES_GATE_FAILED",
              "scale_rows": len(rows), "candidate_scales": list(SCALES),
              "rows": rows, "test_data_used": False, "gate_thresholds_unchanged": True,
              "selected_scale_for_paper_protocol": None,
              "score_bank_sha256": sha(score_path), "score_config_sha256": sha(config_path),
              "claim_boundary": "Train-only scale sensitivity diagnostic. No scale is promoted to a paper-faithful geometry protocol because every candidate fails at least E_proj, Q_sub and S_rho.",
              "failure_summary": {"all_fail_E_proj": all(not row["passes_E_proj"] for row in rows),
                                  "all_fail_Q_sub": all(not row["passes_Q_sub"] for row in rows),
                                  "all_fail_S_rho": all(not row["passes_S_rho"] for row in rows)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.geometry, args.out)
    print(json.dumps({key: report[key] for key in ("status", "scale_rows", "failure_summary")}, indent=2))


if __name__ == "__main__":
    main()
