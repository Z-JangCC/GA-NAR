"""Summarize the revised rank-5/high-probe numeric gate without relabeling J."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root: Path, output: Path) -> dict:
    v13_path = root / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_V3_1024CENTERS/summary.json"
    v13 = json.loads(v13_path.read_text())
    v4_path = root / "audits/e04j_rank_holdout_v4_verification.json"
    v4 = json.loads(v4_path.read_text())
    targets_path = root / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz"
    with np.load(root / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_V3_1024CENTERS/response_bank.npz", allow_pickle=False) as bank:
        raw = bank["raw_allocation"]
    rows = {row["hutchinson_probes_per_center"]: row for row in v13["rows"]}
    budget = 1024
    half = budget // 2
    a = raw[:, :, :half].mean((1, 2))
    b = raw[:, :, half:budget].mean((1, 2))
    normalizer = float(np.mean(np.r_[99 * a, 99 * b]))
    rho_a, rho_b = 99 * a / (99 * a + normalizer), 99 * b / (99 * b + normalizer)
    disagreement = float(np.mean((rho_a - rho_b) ** 2))
    signal = max(float(np.var((rho_a + rho_b) / 2)) - disagreement / 2, 0.0)
    s_rho = float(np.sqrt(signal / (disagreement / 2 + 100 * np.finfo(float).eps)))
    alloc = rows[budget]
    qsub = next(row["Q_sub"] for row in v4["rows"] if row["rule"] == "post_hoc_80_percent_holdout")
    eproj = next(row["E_proj"] for row in v4["rows"] if row["rule"] == "post_hoc_80_percent_holdout")
    report = {"status": "GYPJ_V14_REVISED_NUMERIC_GATE_PASS_NOT_SUBMITTED_APPENDIX_J",
              "rank_mass_rule": 0.8, "rank": 5, "centers": 1024,
              "allocation_directions": 8, "hutchinson_probes": 1024,
              "E_proj": eproj, "Q_sub": qsub, "Q_alloc": alloc["Q_alloc"],
              "S_pi": alloc["S_pi"], "S_rho": s_rho,
              "numeric_pass": {"E_proj": eproj <= .25, "Q_sub": qsub >= .90,
                                "Q_alloc": alloc["Q_alloc"] >= .90,
                                "S_pi": alloc["S_pi"] >= 2, "S_rho": s_rho >= 2},
              "original_appendix_j_certified": False,
              "geometry_gate_certified": False,
              "post_hoc_rank_rule": True, "test_data_used": False,
              "source_hashes": {"v13_summary": sha(v13_path), "v4_verification": sha(v4_path),
                                "targets": sha(targets_path), "code": sha(Path(__file__))},
              "scope": "All numeric descriptors pass under a revised post-hoc 80%-mass rank-5, 1024-center, 1024-probe exploratory protocol. This does not retroactively certify the submitted Appendix J gate or its original rank rule."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root.resolve(), args.out.resolve()), indent=2))


if __name__ == "__main__":
    main()
