"""Diagnose the failed IEEE projection and subspace gates from fixed responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)


BUDGETS = (8, 16, 32, 64)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    folder = root / "rebuttal_runs/E04J_IEEE_DIRECTION_BUDGET_PILOT_V2"
    summary_path, bank_path = folder / "summary.json", folder / "response_bank.npz"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "E04J_IEEE_1024_CENTER_64_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED" or
            summary["center_count"] != 1024 or summary["direction_budgets"] != list(BUDGETS) or
            summary["source_hashes"]["response_bank"] != sha(bank_path) or
            summary["test_data_used"] or summary["full_appendix_j_certified"]):
        raise ValueError("IEEE direction pilot is incomplete or no longer hash-bound")
    with np.load(bank_path, allow_pickle=False) as bank:
        scores, directions, valid = bank["scores"], bank["directions"], bank["valid"]
    if (scores.shape != (1024, 64) or directions.shape != (1024, 64, 99) or
            valid.shape != scores.shape or not valid.all() or not np.isfinite(scores).all()):
        raise ValueError("IEEE direction bank has invalid response arrays")
    rows = []
    for count in BUDGETS:
        selected = scores[:, :count]
        dirs = directions[:, :count]
        dimension = dirs.shape[-1]
        moment = np.einsum("nk,nki,nkj->ij", selected, dirs, dirs) / len(scores)
        raw = ((dimension + 2) * moment / np.trace(moment) - np.eye(dimension)) / 2
        projected, _, _ = project_response_operator(moment)
        _, rank, _ = extract_dominant_response_subspace(projected)
        raw_eigenvalues = np.linalg.eigvalsh((raw + raw.T) / 2)
        eigenvalues = np.linalg.eigvalsh((projected + projected.T) / 2)[::-1]
        half_vectors = []
        for part in (slice(0, 512), slice(512, 1024)):
            half_moment = np.einsum("nk,nki,nkj->ij", selected[part],
                                    dirs[part], dirs[part]) / 512
            _, _, vectors = project_response_operator(half_moment)
            half_vectors.append(vectors[:, :rank])
        singular = np.linalg.svd(half_vectors[0].T @ half_vectors[1],
                                 compute_uv=False)
        e_proj = float(np.linalg.norm(projected - raw) /
                       (np.linalg.norm(raw) + 100 * np.finfo(float).eps))
        q_sub = float(np.mean(singular ** 2))
        saved = next(row for row in summary["rows"]
                     if row["directions_per_center"] == count)
        if (rank != saved["rank"] or
                not np.isclose(e_proj, saved["E_proj"], rtol=0, atol=1e-10) or
                not np.isclose(q_sub, saved["Q_sub"], rtol=0, atol=1e-10)):
            raise ValueError("spectral reconstruction disagrees with original gate")
        negative = raw_eigenvalues[raw_eigenvalues < 0]
        rows.append({"directions_per_center": count, "rank": rank,
                     "E_proj": e_proj, "E_proj_threshold": 0.25,
                     "Q_sub": q_sub, "Q_sub_threshold": 0.90,
                     "E_proj_pass": e_proj <= 0.25,
                     "Q_sub_pass": q_sub >= 0.90,
                     "raw_operator_trace": float(np.trace(raw)),
                     "raw_operator_min_eigenvalue": float(raw_eigenvalues[0]),
                     "raw_operator_negative_eigenvalues": len(negative),
                     "raw_operator_negative_frobenius_fraction": float(
                         np.linalg.norm(negative) / np.linalg.norm(raw_eigenvalues)),
                     "projected_eigengap_at_rank": float(
                         eigenvalues[rank - 1] - eigenvalues[rank]),
                     "half_subspace_min_cosine": float(singular.min()),
                     "half_subspace_mean_squared_cosine": q_sub})
    report = {"status": "E04J_IEEE_SPECTRAL_FAILURE_DIAGNOSTIC_NOT_CERTIFIED",
              "centers": 1024, "direction_budgets": list(BUDGETS),
              "rows": rows,
              "unchanged_gate_thresholds": {"E_proj_max": 0.25,
                                            "Q_sub_min": 0.90},
              "test_data_used": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"direction_summary": sha(summary_path),
                                "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Train-only spectral decomposition of the fixed 1024-center direction-budget bank. Negative eigenvalue mass and half-subspace principal angles diagnose the failed geometry criteria; no estimator, threshold or model output is changed."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({"status": report["status"],
                      "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
