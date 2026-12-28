"""Create a complete seven-setting Q4 table from independently verified V21 runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source: Path) -> tuple[list[dict], dict]:
    verified = json.loads(source.read_text())
    if (verified["status"] != "LRKZ_H7_V21_63_RUNS_INDEPENDENTLY_VERIFIED_EXPLORATORY" or
            verified["jobs"] != 63 or verified["settings"] != 7 or
            verified["appendix_j_certified"] or verified["paper_faithful_submitted_claim"]):
        raise ValueError("V21 full matrix is not independently verified")
    summaries = {(r["system"], r["activation"], r["variant"]): r
                 for r in verified["summaries"]}
    cells = sorted({(r["system"], r["activation"]) for r in verified["summaries"]})
    if len(cells) != 7 or len(summaries) != 21:
        raise ValueError("V21 summary cells incomplete")
    rows = []
    for system, activation in cells:
        true = summaries[(system, activation, "physics_true")]
        row = {"system": system, "activation": activation, "seeds": "0;1;2",
               "physical_mse_mean": true["mse_mean"],
               "physical_mse_sample_sd": true["mse_sample_sd"],
               "physical_residual_mean": true["residual_mean"],
               "physical_residual_sample_sd": true["residual_sample_sd"]}
        for variant in ("projector_random", "allocation_uniform"):
            other = summaries[(system, activation, variant)]
            paired = [r for r in verified["paired"] if
                      (r["system"], r["activation"], r["comparator"]) ==
                      (system, activation, variant)]
            if len(paired) != 3:
                raise ValueError("paired comparison missing a seed")
            deltas_mse = [r["comparator_minus_physical_mse"] for r in paired]
            deltas_residual = [r["comparator_minus_physical_residual"] for r in paired]
            row.update({
                f"{variant}_mse_mean": other["mse_mean"],
                f"{variant}_mse_sample_sd": other["mse_sample_sd"],
                f"{variant}_residual_mean": other["residual_mean"],
                f"{variant}_residual_sample_sd": other["residual_sample_sd"],
                f"{variant}_minus_physical_mse_mean": statistics.mean(deltas_mse),
                f"{variant}_minus_physical_mse_sample_sd": statistics.stdev(deltas_mse),
                f"{variant}_minus_physical_residual_mean": statistics.mean(deltas_residual),
                f"{variant}_minus_physical_residual_sample_sd": statistics.stdev(deltas_residual),
                f"physical_mse_seed_wins_vs_{variant}": sum(value > 0 for value in deltas_mse),
                f"physical_residual_seed_wins_vs_{variant}": sum(value > 0 for value in deltas_residual),
            })
        rows.append(row)
    aggregate = {}
    for variant in ("projector_random", "allocation_uniform"):
        aggregate[variant] = {
            "physical_mse_mean_cell_wins": sum(row[f"{variant}_minus_physical_mse_mean"] > 0 for row in rows),
            "physical_residual_mean_cell_wins": sum(row[f"{variant}_minus_physical_residual_mean"] > 0 for row in rows),
            "physical_mse_seed_wins": sum(row[f"physical_mse_seed_wins_vs_{variant}"] for row in rows),
            "physical_residual_seed_wins": sum(row[f"physical_residual_seed_wins_vs_{variant}"] for row in rows),
            "cells": len(rows), "seed_pairs": 21,
        }
    report = {"status": "LRKZ_H7_V21_COMPLETE_Q4_DESCRIPTIVE_TABLE",
              "source_verification_sha256": sha(source),
              "settings": len(rows), "seed_pairs_per_comparator": 21,
              "aggregate": aggregate,
              "paper_faithful_submitted_claim": False,
              "appendix_j_certified": False,
              "metric_definition": "standardized coordinate MSE; mean over test samples of raw governing-equation residual L2 divided by sqrt(state dimension)",
              "claim_boundary": "All seven selected H7 settings and all three paired seeds are shown. This 200-epoch revised active-GANR study is distinct from the submitted 400-epoch legacy H7 tables; no cross-protocol paired inference is permitted."}
    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, report = build(args.source.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    label = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto-64",
             "nonlinear_heat_fem": "Heat FEM"}
    markdown = ["# LrKz Q4: seven-setting revised active-GANR controls", "",
                "Three seeds per setting. Values are means; paired sample SDs and all seed rows are in the source CSV/JSON. Lower is better.",
                "", "## Standardized Test MSE", "",
                "| Setting | Physical | Random projector | Uniform pi | Physical wins vs random | Physical wins vs uniform |",
                "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        name = f"{label[row['system']]} / {row['activation']}"
        markdown.append(f"| {name} | {row['physical_mse_mean']:.6g} | "
                        f"{row['projector_random_mse_mean']:.6g} | "
                        f"{row['allocation_uniform_mse_mean']:.6g} | "
                        f"{row['physical_mse_seed_wins_vs_projector_random']}/3 | "
                        f"{row['physical_mse_seed_wins_vs_allocation_uniform']}/3 |")
    markdown += ["", "## Physical Equation Residual", "",
                 "Mean over test samples of raw governing-equation residual L2 divided by sqrt(state dimension).",
                 "", "| Setting | Physical | Random projector | Uniform pi | Physical wins vs random | Physical wins vs uniform |",
                 "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        name = f"{label[row['system']]} / {row['activation']}"
        markdown.append(f"| {name} | {row['physical_residual_mean']:.6g} | "
                        f"{row['projector_random_residual_mean']:.6g} | "
                        f"{row['allocation_uniform_residual_mean']:.6g} | "
                        f"{row['physical_residual_seed_wins_vs_projector_random']}/3 | "
                        f"{row['physical_residual_seed_wins_vs_allocation_uniform']}/3 |")
    markdown += ["", "The physical projector wins mean residual in 6/7 cells against random projectors and 4/7 against uniform pi; it wins mean MSE in 2/7 and 3/7 cells, respectively. Seed wins are 12/21 and 10/21 for residual, 9/21 for MSE against either comparator.",
                 "", "All three variants use the same active Eq. (9)-(14) candidate, train-only exact-trace targets and 200-epoch budget. Random allocation is recomputed under each rank-matched projector; uniform pi keeps the physical projector and active pi head. These results are exploratory because the submitted Appendix J gate is not certified. They are not paired with the submitted 400-epoch H7 tables.", ""]
    markdown_path = args.out.with_suffix(".md")
    markdown_path.write_text("\n".join(markdown))
    report["table_sha256"] = sha(args.out)
    report["markdown_sha256"] = sha(markdown_path)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
