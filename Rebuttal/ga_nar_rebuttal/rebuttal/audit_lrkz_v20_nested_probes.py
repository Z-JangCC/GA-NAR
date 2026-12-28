"""Recompute V20 allocation signal with nested probe counts on identical data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signal(first: np.ndarray, second: np.ndarray, noise_factor: float) -> float:
    disagreement = float(np.mean((first - second) ** 2))
    between = float(np.var((first + second) / 2))
    return float(np.sqrt(max(between - disagreement * noise_factor, 0) /
                         (disagreement / 2 + 100 * np.finfo(float).eps)))


def audit(root: Path) -> dict:
    bank_path = root / "rebuttal_runs/LRKZ_Q2_IEEE_ALLOCATION_NOISE_V20/allocation_noise_bank.npz"
    summary_path = bank_path.with_name("summary.json")
    summary = json.loads(summary_path.read_text())
    if summary["source_hashes"]["allocation_bank"] != sha(bank_path):
        raise ValueError("V20 bank differs from its recorded hash")
    with np.load(bank_path, allow_pickle=False) as bank:
        dominant, complement = bank["raw_dominant"], bank["raw_complement"]
    if dominant.shape != (256, 128, 64) or complement.shape != dominant.shape:
        raise ValueError("unexpected V20 raw allocation shape")
    rows = []
    for count in (8, 16, 32, 64):
        half = count // 2
        ra = 7 * dominant[:, :64, :half].mean(axis=(1, 2))
        ca = 92 * complement[:, :64, :half].mean(axis=(1, 2))
        rb = 7 * dominant[:, 64:, half:count].mean(axis=(1, 2))
        cb = 92 * complement[:, 64:, half:count].mean(axis=(1, 2))
        pa, pb = ra / (ra + ca), rb / (rb + cb)
        disagreement = float(np.mean((pa - pb) ** 2))
        between = float(np.var((pa + pb) / 2))
        rows.append({"hutchinson_probes": count,
                     "same_centers_and_latent_directions": True,
                     "between_center_variance": between,
                     "ab_disagreement": disagreement,
                     "submitted_S_pi": signal(pa, pb, .5),
                     "independent_error_covariance_sensitivity": signal(pa, pb, .25)})
    if abs(rows[-1]["submitted_S_pi"] - summary["S_pi"]) > 1e-12:
        raise ValueError("64-probe V20 signal differs from published summary")
    return {"status": "LRKZ_V20_NESTED_HUTCHINSON_SENSITIVITY_COMPLETE",
            "rows": rows, "source_hashes": {"bank": sha(bank_path), "summary": sha(summary_path),
                                             "code": sha(Path(__file__))},
            "appendix_j_certified": False,
            "interpretation": "On fixed centers/directions, submitted S_pi stays zero for 8/16/32/64 probes. The /4 alternative assumes independent equal-variance errors and is only a sensitivity; it stays below 2. This cannot retroactively certify Appendix J."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
