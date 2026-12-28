"""Append three independently verified real-holdout cohorts to the table."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from rebuttal.build_dual_metric_result_table import FIELDS, sha


def build(root: Path, output: Path, manifest_path: Path) -> dict:
    root, output, manifest_path = root.resolve(), output.resolve(), manifest_path.resolve()
    previous_path = root / "outputs/result_tables/rebuttal_exploratory_dual_metrics_v3.csv"
    previous_manifest_path = root / "audits/dual_metric_result_table_v3.json"
    previous = json.loads(previous_manifest_path.read_text())
    if (previous["status"] != "DUAL_METRIC_RESULT_TABLE_102_ROWS_DESCRIPTIVE" or
            previous["rows"] != 102 or previous["csv_sha256"] != sha(previous_path)):
        raise ValueError("prior 102-row dual-metric table is stale")
    with previous_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("prior dual-metric schema changed")
        rows = list(reader)
    if len(rows) != 102:
        raise ValueError("prior dual-metric table has wrong row count")
    source_path = root / "audits/g1_holdout_v10_verification.json"
    source = json.loads(source_path.read_text())
    cohorts = {"v9_no_aux", "v9_rho_pi_aux", "v10_rho_pi_physics"}
    if (source["status"] != "PASS_G1_IEEE_V10_NEW_HOLDOUT_MSE_RESIDUAL_REPLAYED_EXPLORATORY" or
            source["jobs"] != 9 or source["holdout_count"] != 2000 or
            source["holdout_used_for_selection"] or
            source["original_test_re_evaluated"] or
            source["paper_faithful_result"] or source["geometry_gate_certified"] or
            set(source["by_cohort"]) != cohorts):
        raise ValueError("V10 holdout dual-metric evidence is incomplete")
    for cohort, item in source["by_cohort"].items():
        values = (item["mse_mean"], item["mse_sample_sd"],
                  item["residual_mean"], item["residual_sample_sd"])
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("V10 holdout summary contains invalid metrics")
        rows.append({"experiment": "G1_V10", "cohort": "independent_real_solver_holdout",
                     "system": "ieee118_acpf", "activation": "relu",
                     "variant": cohort, "bank_seed": "", "seed_count": 3,
                     "mse_mean": item["mse_mean"],
                     "mse_sample_sd": item["mse_sample_sd"],
                     "residual_mean": item["residual_mean"],
                     "residual_sample_sd": item["residual_sample_sd"],
                     "evidence_class": "EXPLORATORY_NEW_REAL_HOLDOUT_GATE_FAILED",
                     "source_path": str(source_path.relative_to(root)),
                     "source_sha256": sha(source_path)})
    if len(rows) != 105 or any(not row["mse_mean"] or not row["residual_mean"]
                               for row in rows):
        raise ValueError("105-row MSE/residual table is incomplete")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "DUAL_METRIC_RESULT_TABLE_105_ROWS_DESCRIPTIVE",
              "rows": len(rows), "metric_pair": previous["metric_pair"],
              "csv_sha256": sha(output),
              "source_hashes": {"v3_csv": sha(previous_path),
                                "v3_manifest": sha(previous_manifest_path),
                                "v10_holdout": sha(source_path),
                                "code": sha(Path(__file__))},
              "paper_faithful_result": False,
              "scope": "All 105 rows report MSE and physical residual. The new three rows use one independently generated real-solver holdout for frozen V9/V10 cohorts; the original test is not rerun and the geometry gate remains failed."}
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
