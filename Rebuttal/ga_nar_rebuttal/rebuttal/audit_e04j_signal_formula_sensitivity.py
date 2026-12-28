"""Compare submitted Appendix J signal formula with a covariance sensitivity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    source_path = root / "audits/e04j_allocation_direction_v6_verification.json"
    pdf_path = root.parent / "Doc/61524_GA_NAR_Geometry_Adaptive.pdf"
    source = json.loads(source_path.read_text())
    if (source["status"] != "PASS_E04J_IEEE_V6_ALLOCATION_DIRECTION_DIAGNOSTIC_NOT_GATE" or
            source["test_data_used"] or source["full_appendix_j_certified"] or
            source["direction_budgets"] != [8, 16, 32, 64]):
        raise ValueError("V6 allocation signal is not verified")
    eps = np.finfo(float).eps
    rows = []
    for row in source["rows"]:
        between = row["between_center_variance"]
        disagreement = row["half_probe_disagreement"]
        original_variance = max(between - disagreement / 2, 0)
        covariance_variance = max(between - disagreement / 4, 0)
        denominator = disagreement / 2 + 100 * eps
        original_ratio = float(np.sqrt(original_variance / denominator))
        covariance_ratio = float(np.sqrt(covariance_variance / denominator))
        if not np.isclose(original_ratio, row["S_pi"], rtol=0, atol=1e-12):
            raise ValueError("submitted-formula calculation differs from verified V6 S_pi")
        rows.append({"allocation_directions_per_center": row["allocation_directions_per_center"],
                     "submitted_S_pi": original_ratio,
                     "covariance_sensitivity_S_pi": covariance_ratio,
                     "submitted_signal_variance": original_variance,
                     "covariance_sensitivity_signal_variance": covariance_variance,
                     "submitted_threshold": 2.0,
                     "submitted_pass": original_ratio >= 2,
                     "covariance_sensitivity_numeric_pass": covariance_ratio >= 2})
    report = {"status": "E04J_SUBMITTED_SIGNAL_FORMULA_CONFIRMED_SENSITIVITY_STILL_FAILS",
              "submitted_pdf_printed_page": 36,
              "submitted_equations": [101, 102, 103, 104],
              "submitted_signal_rule": "max(Var((A+B)/2) - E[(A-B)^2]/2, 0)",
              "alternative_rule": "max(Var((A+B)/2) - E[(A-B)^2]/4, 0)",
              "alternative_requires_independent_equal_bias_replicate_assumption": True,
              "alternative_is_not_submitted_gate": True,
              "rows": rows,
              "all_submitted_S_pi_fail": all(not row["submitted_pass"] for row in rows),
              "all_covariance_sensitivity_S_pi_below_2": all(
                  not row["covariance_sensitivity_numeric_pass"] for row in rows),
              "test_data_used": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"v6_verification": sha(source_path),
                                "submitted_pdf": sha(pdf_path),
                                "code": sha(Path(__file__))},
              "scope": "The code's /2 subtraction matches submitted Appendix J equations 101-104. A /4 covariance sensitivity assumes independent equal-bias replicate errors and is not used to certify or change the original gate; both versions remain below S_pi=2 on verified V6 train-only data."}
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
