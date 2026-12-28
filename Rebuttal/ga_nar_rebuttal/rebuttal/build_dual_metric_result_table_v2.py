"""Append verified Heat solver-budget cohorts to the frozen dual-metric table."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from rebuttal.build_dual_metric_result_table import FIELDS, sha


def build(root: Path, output: Path, manifest_path: Path) -> dict:
    root, output, manifest_path = root.resolve(), output.resolve(), manifest_path.resolve()
    previous_csv = root / "outputs/result_tables/rebuttal_exploratory_dual_metrics_v1.csv"
    previous_manifest_path = root / "audits/dual_metric_result_table.json"
    previous_manifest = json.loads(previous_manifest_path.read_text())
    if (previous_manifest["status"] != "DUAL_METRIC_RESULT_TABLE_97_ROWS_DESCRIPTIVE" or
            previous_manifest["rows"] != 97 or
            previous_manifest["csv_sha256"] != sha(previous_csv)):
        raise ValueError("prior 97-row dual-metric table is stale")
    with previous_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("prior dual-metric table schema changed")
        rows = list(reader)
    if len(rows) != 97:
        raise ValueError("prior dual-metric rows are incomplete")
    heat_path = root / "audits/e05_heat_equal_solver_training_verification.json"
    heat = json.loads(heat_path.read_text())
    if (heat["status"] != "E05_HEAT_EQUAL_NOMINAL_SOLVER_9_RUNS_VERIFIED" or
            heat["jobs"] != 9 or heat["test_used_for_selection"] or
            heat["paper_faithful_result"] or not heat["nominal_solver_calls_matched"] or
            set(heat["by_cohort"]) != {
                "baseline_n", "baseline_nplus", "candidate_n_locked"}):
        raise ValueError("Heat prospective dual-metric evidence is incomplete")
    for cohort, item in heat["by_cohort"].items():
        values = (item["mse_mean"], item["mse_sample_sd"],
                  item["residual_mean"], item["residual_sample_sd"])
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("Heat prospective summary has invalid MSE/residual")
        rows.append({"experiment": "E05", "cohort": "heat_prospective_nominal_solver_calls",
                     "system": "nonlinear_heat_fem", "activation": "softplus",
                     "variant": cohort, "bank_seed": "", "seed_count": 3,
                     "mse_mean": item["mse_mean"],
                     "mse_sample_sd": item["mse_sample_sd"],
                     "residual_mean": item["residual_mean"],
                     "residual_sample_sd": item["residual_sample_sd"],
                     "evidence_class": "EXPLORATORY_EQUAL_NOMINAL_SOLVER_CALLS_WALL_UNMATCHED",
                     "source_path": str(heat_path.relative_to(root)),
                     "source_sha256": sha(heat_path)})
    if len(rows) != 100 or any(not row["mse_mean"] or not row["residual_mean"]
                               for row in rows):
        raise ValueError("100-row MSE/residual table is incomplete")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "DUAL_METRIC_RESULT_TABLE_100_ROWS_DESCRIPTIVE",
              "rows": len(rows), "metric_pair": previous_manifest["metric_pair"],
              "csv_sha256": sha(output),
              "source_hashes": {"v1_csv": sha(previous_csv),
                                "v1_manifest": sha(previous_manifest_path),
                                "heat_dual_metrics": sha(heat_path),
                                "code": sha(Path(__file__))},
              "paper_faithful_result": False,
              "scope": "All 100 rows report MSE and physical residual. Heat's nominal continuation-call budget is matched, but measured wall time is not; both views remain explicit in the source audit."}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root, args.out, args.manifest)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
