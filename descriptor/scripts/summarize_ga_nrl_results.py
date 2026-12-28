"""Create a compact paper table from GA-NRL allocation evidence."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def main(root: str = "results/ga_nrl") -> int:
    root_path = Path(root)
    rows = list(csv.DictReader((root_path / "allocation_router.csv").open(newline="")))
    summary = []
    for benchmark in sorted({row["benchmark"] for row in rows}):
        current = [row for row in rows if row["benchmark"] == benchmark]
        summary.append({
            "benchmark": benchmark,
            "seeds": len(current),
            "rank": int(current[0]["rank"]),
            "centers": int(current[0]["centers"]),
            "allocation_mse_mean": float(np.mean([float(row["allocation_mse"]) for row in current])),
            "allocation_mse_std": float(np.std([float(row["allocation_mse"]) for row in current], ddof=1)) if len(current) > 1 else 0.0,
            "validation_loss_mean": float(np.mean([float(row["validation_loss"]) for row in current])),
            "mean_capacity": float(current[0]["mean_capacity"]),
            "target_conservation_error": float(current[0]["geometry_conservation_error"]),
            "predicted_simplex_error_max": float(max(float(row["conservation_max_error"]) for row in current)),
            "status": "RESOLVED" if all(row["status"] == "RESOLVED" for row in current) else "UNRESOLVED",
        })
    fields = list(summary[0]) if summary else ["status"]
    with (root_path / "allocation_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(summary)
    (root_path / "allocation_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    paper_table = Path("paper_outputs/tables/ga_nrl_allocation_summary.csv")
    paper_table.parent.mkdir(parents=True, exist_ok=True)
    with paper_table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(summary)
    tex_table = Path("paper_outputs/tables/ga_nrl_allocation_summary.tex")
    columns = ["benchmark", "seeds", "rank", "centers", "allocation_mse_mean", "allocation_mse_std", "mean_capacity", "target_conservation_error", "predicted_simplex_error_max", "status"]
    lines = [r"\begin{table}[ht]", r"\centering", r"\caption{GA-NRL allocation-only formal results.}", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule", "Benchmark & Seeds & Rank & Centers & MSE mean & MSE s.d. & Mean capacity & Target conservation & Simplex error & Status \\", r"\midrule"]
    for row in summary:
        lines.append(f"{row['benchmark']} & {row['seeds']} & {row['rank']} & {row['centers']} & {float(row['allocation_mse_mean']):.6f} & {float(row['allocation_mse_std']):.6f} & {float(row['mean_capacity']):.4f} & {float(row['target_conservation_error']):.2e} & {float(row['predicted_simplex_error_max']):.2e} & {row['status']} \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    tex_table.write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
