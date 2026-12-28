"""Summarize NRGD response-geometry controls and comparisons."""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np

LABELS = {"ga_nrl_geometry_router": "NRGD (response geometry)", "input_only_simplex_router": "Raw-input control", "random_geometry_router": "Random-projector control", "scalar_capacity_uniform_router": "Intensity-only control", "constant_mean_target": "Mean-target control"}

def main(root: str = "results/ga_nrl_five") -> int:
    root_path = Path(root)
    with (root_path / "baseline_comparison.csv").open(newline="") as handle: rows = list(csv.DictReader(handle))
    summary = []
    for benchmark in sorted({row["benchmark"] for row in rows}):
        current = [row for row in rows if row["benchmark"] == benchmark]
        full = np.mean([float(row["allocation_mse"]) for row in current if row["method"] == "ga_nrl_geometry_router"])
        for method, label in LABELS.items():
            values = [row for row in current if row["method"] == method]
            if not values: continue
            mse_values = [float(row["allocation_mse"]) for row in values]
            summary.append({
                "benchmark": benchmark,
                "method": method,
                "label": label,
                "seeds": len(values),
                "allocation_mse_mean": float(np.mean(mse_values)),
                "allocation_mse_std": float(np.std(mse_values, ddof=1)) if len(values) > 1 else 0.0,
                "capacity_mse_mean": float(np.mean([float(row["capacity_mse"]) for row in values])),
                "mode_fraction_mse_mean": float(np.mean([float(row["mode_fraction_mse"]) for row in values])),
                "mode_fraction_nmse_mean": float(np.mean([float(row["mode_fraction_normalized_mse"]) for row in values])),
                "mode_fraction_mean_correlation": float(np.mean([float(row["mode_fraction_mean_correlation"]) for row in values])),
                "relative_to_nrgd": float(np.mean(mse_values) / full),
                "status": "RESOLVED" if all(row["status"] == "RESOLVED" for row in values) else "UNRESOLVED",
            })
    out = root_path / "baseline_comparison_summary.csv"; fields = list(summary[0])
    with out.open("w", newline="") as handle: writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(summary)
    # Keep a compact audit summary for the deliberately non-formal
    # validation-mean oracle.  It is useful for quantifying the leakage effect
    # without allowing the oracle into the method ranking.
    oracle_path = root_path / "baseline_comparison_oracle.csv"
    if oracle_path.exists():
        with oracle_path.open(newline="") as handle: oracle_rows = list(csv.DictReader(handle))
        oracle_summary = []
        for benchmark in sorted({row["benchmark"] for row in oracle_rows}):
            values = [row for row in oracle_rows if row["benchmark"] == benchmark]
            oracle_summary.append({
                "benchmark": benchmark,
                "method": "constant_validation_mean_oracle",
                "seeds": len(values),
                "allocation_mse_mean": float(np.mean([float(row["allocation_mse"]) for row in values])),
                "capacity_mse_mean": float(np.mean([float(row["capacity_mse"]) for row in values])),
                "mode_fraction_mse_mean": float(np.mean([float(row["mode_fraction_mse"]) for row in values])),
                "mode_fraction_nmse_mean": float(np.mean([float(row["mode_fraction_normalized_mse"]) for row in values])),
                "mode_fraction_mean_correlation": float(np.mean([float(row["mode_fraction_mean_correlation"]) for row in values])),
                "status": "AUDIT_ONLY",
            })
        oracle_out = root_path / "baseline_comparison_oracle_summary.csv"
        with oracle_out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(oracle_summary[0])); writer.writeheader(); writer.writerows(oracle_summary)
    paper = Path("paper_outputs/tables/five_benchmark_baseline_comparison.csv"); paper.parent.mkdir(parents=True, exist_ok=True)
    with paper.open("w", newline="") as handle: writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(summary)
    report = ["# NRGD response-geometry comparison", "", "The formal Mean-target control estimates its simplex mean on the training partition only and is evaluated on the held-out validation partition. The previous validation-mean construction is saved separately as an AUDIT_ONLY oracle and is not used for the formal comparison. Relative MSE is method MSE divided by the NRGD response-geometry-router MSE on the same benchmark. Normalized subspace-allocation MSE divides by the held-out target variance; mean correlation and raw per-mode correlation vectors are complementary diagnostics.", "", "| Benchmark | Method | Allocation MSE | Relative to NRGD | Capacity MSE | Subspace-allocation MSE | Norm. allocation MSE | Mean mode corr. |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary: report.append(f"| {row['benchmark']} | {row['label']} | {float(row['allocation_mse_mean']):.6f} ± {float(row['allocation_mse_std']):.6f} | {float(row['relative_to_nrgd']):.2f}× | {float(row['capacity_mse_mean']):.6f} | {float(row['mode_fraction_mse_mean']):.6f} | {float(row['mode_fraction_nmse_mean']):.3f} | {float(row['mode_fraction_mean_correlation']):.3f} |")
    if oracle_path.exists():
        report.extend(["", "The validation-mean oracle is audit-only and uses the held-out targets to estimate its constant. It must not be interpreted as an independent baseline."])
    Path("paper_outputs/five_benchmark_baseline_comparison.md").write_text("\n".join(report) + "\n"); print("\n".join(report)); return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--root", default="results/ga_nrl_five"); raise SystemExit(main(parser.parse_args().root))
