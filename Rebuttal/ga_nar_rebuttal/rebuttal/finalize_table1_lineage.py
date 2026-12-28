"""Verify captured Table 1 seed rows against the submitted derived table."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


METHODS = (("Deployable input", "NRGD"),
           ("Privileged geometry sketch", "NRGD"),
           ("Deployable input", "Raw-input control"),
           ("Deployable input", "Random-projector control"),
           ("Deployable input", "Intensity-only control"),
           ("Deployable input", "Mean-target control"))
METRICS = ("allocation_mse", "capacity_mse", "fraction_nmse")
ARCHIVED = Path("descriptor/") / \
           "paper_outputs/tables/table_nrgd_geometry_sketch.csv"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", type=Path, required=True)
    parser.add_argument("--pdf-check", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    refit = args.refit.resolve()
    status = json.loads((refit / "table1_refit_status.json").read_text())
    if status["maximum_summary_difference"] > 1e-6 or len(status["systems"]) != 5:
        raise ValueError("complete five-system refit has not passed its source-summary check")
    captured = read_csv(refit / "table1_refit_seed_rows.csv")
    archived = {(r["benchmark"], r["input_class"], r["input"]): r for r in read_csv(ARCHIVED)}
    pdf = {(r["system"], r["input_class"], r["method"], r["metric"]): r
           for r in read_csv(args.pdf_check)}
    selected = [r for r in captured if (r["input_class"], r["method"]) in METHODS]
    if len(captured) != 150 or len(selected) != 90:
        raise ValueError(f"unexpected refit rows: {len(captured)} total, {len(selected)} selected")
    groups = defaultdict(list)
    rows = []
    for row in selected:
        system = row["benchmark"]
        groups[(system, row["input_class"], row["method"])].append(row)
        hashes = status["asset_hashes"][system]
        rows.append({"pdf_table": "Table 1", "system": system,
                     "input_class": row["input_class"], "method": row["method"],
                     "router_seed": row["router_seed"], "split_seed": row["split_seed"],
                     "allocation_mse": row["allocation_mse"],
                     "capacity_mse": row["capacity_mse"],
                     "fraction_nmse": row["fraction_nmse"],
                     "target_sha256": hashes["target_sha256"],
                     "local_geometry_sha256": hashes["local_geometry_sha256"],
                     "builder_sha256": status["source_hashes"]["builder_sha256"],
                     "training_code_sha256": status["source_hashes"]["training_code_sha256"],
                     "baseline_comparison_sha256": status["source_hashes"]["baseline_comparison_sha256"],
                     "evidence": ("REFIT_CURRENT_ENVIRONMENT" if row["input_class"] ==
                                  "Privileged geometry sketch" or row["method"] == "NRGD" else
                                  "REUSED_ARCHIVED_PER_SEED_BASELINE_CSV")})
    if len(groups) != 30:
        raise ValueError(f"expected 30 Table 1 method-system groups, found {len(groups)}")
    comparisons = []
    for key, seed_rows in sorted(groups.items()):
        system, input_class, method = key
        if sorted(int(row["router_seed"]) for row in seed_rows) != [0, 1, 2]:
            raise ValueError(f"incomplete router seeds: {key}")
        source = archived[key]
        for metric in METRICS:
            values = [float(row[metric]) for row in seed_rows]
            mean, sd = statistics.mean(values), statistics.stdev(values)
            source_mean, source_sd = float(source[metric]), float(source[metric + "_std"])
            printed = pdf[(system, input_class, method, metric)]
            if not printed["mean_rounding_match"] == "True" or not printed["sd_rounding_match"] == "True":
                raise ValueError(f"submitted PDF did not match archived summary: {key} {metric}")
            scale = float(printed["pdf_scale"])
            mean_tolerance = 0.5 * 10 ** -len(printed["pdf_mean"].split(".")[1])
            sd_tolerance = 0.5 * 10 ** -len(printed["pdf_sample_sd"].split(".")[1])
            refit_pdf_match = (abs(mean / scale - float(printed["pdf_mean"])) <= mean_tolerance + 1e-8
                               and abs(sd / scale - float(printed["pdf_sample_sd"])) <= sd_tolerance + 1e-8)
            if not refit_pdf_match:
                raise ValueError(f"refit does not match submitted PDF display: {key} {metric}")
            comparisons.append({"system": system, "input_class": input_class,
                                "method": method, "metric": metric,
                                "refit_mean": mean, "refit_sample_sd": sd,
                                "archived_mean": source_mean, "archived_sample_sd": source_sd,
                                "mean_abs_difference": abs(mean - source_mean),
                                "sd_abs_difference": abs(sd - source_sd),
                                "pdf_mean": printed["pdf_mean"],
                                "pdf_sample_sd": printed["pdf_sample_sd"],
                                "refit_matches_pdf_display": refit_pdf_match,
                                "source_status": "REFIT_RECOMPUTED_NOT_CHECKPOINT_REPLAYED"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    check_path = args.out.with_name("table1_seed_refit_check.csv")
    with check_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader(); writer.writerows(comparisons)
    worst = max(max(row["mean_abs_difference"], row["sd_abs_difference"]) for row in comparisons)
    result = {"status": "PASS_PDF_PRECISION" if worst <= 1e-6 else "MISMATCH",
              "seed_rows": len(rows), "numeric_cells": len(comparisons),
              "pdf_display_matches": sum(row["refit_matches_pdf_display"] for row in comparisons),
              "max_mean_or_sd_abs_difference": worst,
              "refitted_seed_rows": sum(r["evidence"] == "REFIT_CURRENT_ENVIRONMENT" for r in rows),
              "reused_baseline_seed_rows": sum(r["evidence"] == "REUSED_ARCHIVED_PER_SEED_BASELINE_CSV" for r in rows),
              "evidence_strength": "CURRENT_ENVIRONMENT_REFIT_AND_ARCHIVED_SEED_CSV_NO_CHECKPOINT_ARCHIVE",
              "source_refit": str(refit)}
    args.out.with_name("table1_seed_refit_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS_PDF_PRECISION":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
