"""Build a paper-facing summary for the leakage-fixed GA-NRL study."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def mean_metric(rows, method, key):
    values = [float(row[key]) for row in rows if row["method"] == method]
    return float(np.mean(values))


def main(nominal: str, heterogeneous: str, oracle: str, output: str) -> int:
    nominal_rows = list(csv.DictReader((Path(nominal) / "baseline_comparison.csv").open(newline="")))
    heterogeneous_rows = list(csv.DictReader((Path(heterogeneous) / "baseline_comparison.csv").open(newline=""))) if (Path(heterogeneous) / "baseline_comparison.csv").exists() else []
    records = []
    for population, rows, root in (("nominal_train_only", nominal_rows, Path(nominal)), ("heterogeneous_scale_audit", heterogeneous_rows, Path(heterogeneous))):
        for benchmark in sorted({row["benchmark"] for row in rows}):
            current = [row for row in rows if row["benchmark"] == benchmark]
            artifact = np.load(root / "artifacts" / f"{benchmark}_allocation_target.npz")
            valid = artifact["valid_centers"].astype(bool)
            records.append({
                "population": population,
                "benchmark": benchmark,
                "centers": int(valid.sum()),
                "alpha_std": float(artifact["total_capacity"][valid].std()),
                "mean_fraction_std": float(artifact["mode_fractions"][valid].std(axis=0).mean()),
                "ga_allocation_mse": mean_metric(current, "ga_nrl_geometry_router", "allocation_mse"),
                "constant_allocation_mse": mean_metric(current, "constant_mean_target", "allocation_mse"),
                "ga_capacity_mse": mean_metric(current, "ga_nrl_geometry_router", "capacity_mse"),
                "constant_capacity_mse": mean_metric(current, "constant_mean_target", "capacity_mse"),
                "ga_fraction_mse": mean_metric(current, "ga_nrl_geometry_router", "mode_fraction_mse"),
                "constant_fraction_mse": mean_metric(current, "constant_mean_target", "mode_fraction_mse"),
                "ga_fraction_nmse": mean_metric(current, "ga_nrl_geometry_router", "mode_fraction_normalized_mse"),
                "constant_fraction_nmse": mean_metric(current, "constant_mean_target", "mode_fraction_normalized_mse"),
            })
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    fields = list(records[0])
    with (out / "fixed_ga_nrl_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    report = ["# Leakage-fixed GA-NRL result audit", "", "The formal nominal population uses train-only preprocessing and train-only mean-strength normalization. The scale-mixture population is an audit, not a replacement for the nominal protocol. The direct geometry oracle is reported separately because it receives realized local mode strengths rather than deployable state inputs.", "", "| Population | Benchmark | centers | alpha std | mean fraction std | GA allocation | Constant allocation | GA capacity | Constant capacity | GA fraction | Constant fraction | GA fraction NMSE | Constant fraction NMSE |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"synthetic": "Synthetic", "ieee118_rich": "IEEE-118 rich", "coupled_duffing": "Duffing", "allen_cahn_2d": "Allen--Cahn", "shallow_water_2d": "Shallow-water"}
    for row in records:
        display_row = dict(row); display_row["benchmark"] = labels.get(row["benchmark"], row["benchmark"])
        report.append("| {population} | {benchmark} | {centers} | {alpha_std:.4f} | {mean_fraction_std:.4f} | {ga_allocation_mse:.6f} | {constant_allocation_mse:.6f} | {ga_capacity_mse:.6f} | {constant_capacity_mse:.6f} | {ga_fraction_mse:.6f} | {constant_fraction_mse:.6f} | {ga_fraction_nmse:.3f} | {constant_fraction_nmse:.3f} |".format(**display_row))
    oracle_path = Path(oracle) / "geometry_oracle_summary.json"
    if oracle_path.exists():
        report.extend(["", "## Realized-geometry input oracle", "", "The oracle receives mode strengths, complement strength, and total strength directly. Its nominal validation MSE and normalized fraction NMSE values are:", ""])
        oracle_rows = __import__("json").loads(oracle_path.read_text())
        for benchmark, values in sorted(oracle_rows.items()):
            report.append(f"- {labels.get(benchmark, benchmark)}: allocation MSE {values['allocation_mse']:.3g}, fraction MSE {values['mode_fraction_mse']:.3g}, fraction NMSE {values['mode_fraction_normalized_mse']:.3f}, mean correlation {values['mode_fraction_mean_correlation']:.3f}")
    (out / "fixed_ga_nrl_result_audit.md").write_text("\n".join(report) + "\n")
    print("\n".join(report)); return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--nominal", default="results/ga_nrl_fixed_nominal_v2"); parser.add_argument("--heterogeneous", default="results/ga_nrl_fixed_heterogeneous_v3"); parser.add_argument("--oracle", default="results/ga_nrl_fixed_nominal_v2"); parser.add_argument("--output", default="paper_outputs/fixed_ga_nrl"); args = parser.parse_args(); raise SystemExit(main(args.nominal, args.heterogeneous, args.oracle, args.output))
