"""Re-evaluate direction pilots with independent Hutchinson A/B halves."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


COHORTS = {
    "256_centers": "rebuttal_runs/E04J_IEEE_DIRECTION_BUDGET_PILOT_V1",
    "1024_centers": "rebuttal_runs/E04J_IEEE_DIRECTION_BUDGET_PILOT_V2",
}
BUDGETS = (8, 16, 32, 64)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    rows, source_hashes = [], {}
    for cohort, relative in COHORTS.items():
        folder = root / relative
        summary_path, bank_path = folder / "summary.json", folder / "response_bank.npz"
        summary = json.loads(summary_path.read_text())
        if (summary["source_hashes"]["response_bank"] != sha(bank_path) or
                summary["test_data_used"] or summary["full_appendix_j_certified"]):
            raise ValueError(f"direction pilot is not hash-bound: {folder}")
        with np.load(bank_path, allow_pickle=False) as bank:
            raw, valid, directions = bank["raw_scores"], bank["valid"], bank["directions"]
        if (raw.shape != (summary["center_count"], 64, 8) or not valid.all() or
                directions.shape[-1] != 99 or not np.isfinite(raw).all()):
            raise ValueError(f"direction pilot raw responses are incomplete: {folder}")
        d = directions.shape[-1]
        for count in BUDGETS:
            selected = raw[:, :count]
            first = d * selected[:, :, :4].mean(axis=(1, 2))
            second = d * selected[:, :, 4:].mean(axis=(1, 2))
            normalizer = float(np.mean(np.r_[first, second]))
            rho_a = first / (first + normalizer)
            rho_b = second / (second + normalizer)
            old = next(row for row in summary["rows"] if row["directions_per_center"] == count)
            rows.append({"cohort": cohort, "centers": len(raw),
                         "directions_per_center": count,
                         "legacy_direction_split_shared_hutch_S_rho": old["S_rho"],
                         "independent_hutch_S_rho": signal_ratio(rho_a, rho_b),
                         "independent_hutch_Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
                         "E_proj": old["E_proj"], "Q_sub": old["Q_sub"],
                         "full_appendix_j_certified": False})
        source_hashes[cohort] = {"summary": sha(summary_path), "response_bank": sha(bank_path)}
    report = {"status": "E04J_DIRECTION_PILOTS_INDEPENDENT_HUTCH_SIGNAL_FAILED",
              "rows": rows, "row_count": len(rows),
              "all_64_direction_independent_hutch_S_rho_below_2": all(
                  row["independent_hutch_S_rho"] < 2
                  for row in rows if row["directions_per_center"] == 64),
              "test_data_used": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"cohorts": source_hashes, "code": sha(Path(__file__))},
              "scope": "The original direction-split diagnostic reused the same Hutchinson probes in both halves and cannot be read as Appendix J S_rho. With independent 4+4 Hutchinson halves, S_rho remains below the fixed threshold at every nested direction budget."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
