"""Append verified revised-supervision cohorts to the versioned dual-metric table."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from rebuttal.build_dual_metric_result_table import FIELDS, sha


def build(root: Path, output: Path, manifest_path: Path) -> dict:
    root, output, manifest_path = root.resolve(), output.resolve(), manifest_path.resolve()
    previous_path = root / "outputs/result_tables/rebuttal_exploratory_dual_metrics_v2.csv"
    previous_manifest_path = root / "audits/dual_metric_result_table_v2.json"
    previous = json.loads(previous_manifest_path.read_text())
    if (previous["status"] != "DUAL_METRIC_RESULT_TABLE_100_ROWS_DESCRIPTIVE" or
            previous["rows"] != 100 or previous["csv_sha256"] != sha(previous_path)):
        raise ValueError("prior 100-row dual-metric table is stale")
    with previous_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("prior dual-metric schema changed")
        rows = list(reader)
    if len(rows) != 100:
        raise ValueError("prior dual-metric table has wrong row count")
    source_path = root / "audits/g1_revised_supervision_v9_verification.json"
    source = json.loads(source_path.read_text())
    if (source["status"] != "G1_REVISED_EXACT_TRACE_6_RUNS_MSE_RESIDUAL_VERIFIED_NOT_PAPER_CLAIM" or
            source["jobs"] != 6 or source["test_used_for_selection"] or
            source["paper_faithful_result"] or source["geometry_targets_certified"] or
            not source["same_projector_and_capacity"] or
            set(source["by_variant"]) != {"revised_no_aux", "revised_rho_pi_aux"}):
        raise ValueError("V9 dual-metric source is incomplete")
    for variant, item in source["by_variant"].items():
        values = (item["mse_mean"], item["mse_sample_sd"],
                  item["residual_mean"], item["residual_sample_sd"])
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("V9 dual-metric summary is nonfinite or negative")
        rows.append({"experiment": "G1_V9", "cohort": "revised_exact_trace_rank80",
                     "system": "ieee118_acpf", "activation": "relu",
                     "variant": variant, "bank_seed": "", "seed_count": 3,
                     "mse_mean": item["mse_mean"],
                     "mse_sample_sd": item["mse_sample_sd"],
                     "residual_mean": item["residual_mean"],
                     "residual_sample_sd": item["residual_sample_sd"],
                     "evidence_class": "EXPLORATORY_REVISED_EXACT_TARGETS_GATE_FAILED",
                     "source_path": str(source_path.relative_to(root)),
                     "source_sha256": sha(source_path)})
    if len(rows) != 102 or any(not row["mse_mean"] or not row["residual_mean"]
                                for row in rows):
        raise ValueError("102-row MSE/residual table is incomplete")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "DUAL_METRIC_RESULT_TABLE_102_ROWS_DESCRIPTIVE",
              "rows": len(rows), "metric_pair": previous["metric_pair"],
              "csv_sha256": sha(output),
              "source_hashes": {"v2_csv": sha(previous_path),
                                "v2_manifest": sha(previous_manifest_path),
                                "v9_supervision": sha(source_path),
                                "code": sha(Path(__file__))},
              "paper_faithful_result": False,
              "scope": "All 102 rows report MSE and physical residual. The new V9 pairs compare revised rank-5 candidates with and without train-only exact-trace auxiliary loss; the geometry gate remains failed."}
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
