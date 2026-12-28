"""Render the paired Table-4 router comparison with per-benchmark ranks."""
from pathlib import Path
import csv

labels = {
    "synthetic": "Synthetic",
    "ieee118_rich": "IEEE-118 rich",
    "coupled_duffing": "Duffing",
    "allen_cahn_2d": "Allen--Cahn",
    "shallow_water_2d": "Shallow-water",
}

# Lower is better for errors; higher is better for capacity R2/correlation.
# Metrics shown in Table 4.  Fraction (R^2) is intentionally not included;
# its normalized-error equivalent is the explicitly reported fraction NMSE.
METRICS = {
    "allocation_mse": False,
    "capacity_mse": False,
    "capacity_r2": True,
    "fraction_nmse": False,
    "fraction_mean_correlation": True,
}


def ranked_values(block: list[dict[str, str]], key: str, higher_is_better: bool) -> tuple[float, float]:
    values = np.asarray([float(row[key]) for row in block], dtype=float)
    # Rank distinct means. If two methods tie at the best value, both receive
    # the best mark and the next distinct value remains the runner-up.
    ordered = np.sort(np.unique(values))[::-1] if higher_is_better else np.sort(np.unique(values))
    return float(ordered[0]), float(ordered[1] if len(ordered) > 1 else ordered[0])


def fmt(row: dict[str, str], key: str, scale: float = 1.0, best: float | None = None, second: float | None = None, atol: float = 1e-12) -> str:
    mean = float(row[key]) * scale
    std = float(row.get(f"{key}_std", 0.0)) * scale
    text = f"{mean:.3f}\\,$\\pm$\\,{std:.3f}"
    if best is not None and abs(float(row[key]) - best) <= atol:
        return rf"\textbf{{\underline{{{text}}}}}"
    if second is not None and abs(float(row[key]) - second) <= atol:
        return rf"\underline{{{text}}}"
    return text


import numpy as np

with open("paper_outputs/tables/table_nrgd_geometry_sketch.csv", newline="") as handle:
    rows = list(csv.DictReader(handle))

out = [
    r"\begin{table}[h]",
    r"\caption{Leakage-free paired NRGD response-geometry comparison. For each benchmark, the upper row for a method uses the deployable input contract and the lower row uses a privileged finite directional geometry sketch. The sketch contains neither the frozen modal projections nor the exact target trace; it is therefore a learned diagnostic, not the analytic descriptor-cache ceiling. Values are mean$\pm$standard deviation over three router seeds; MSEs are in units of $10^{-3}$, except the dimensionless normalized fraction NMSE. Within each benchmark and metric column, the best value is bold-underlined and the second-best value is underlined. The two Mean-target rows are identical by construction because both are the same train-mean predictor and do not use an input.}",
    r"\label{tab:geometry-sketch}",
    r"\centering",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{2pt}",
    r"\begin{tabular}{llrrrrr}",
    r"\toprule",
    r"Benchmark & Input & allocation MSE $\downarrow$ & capacity MSE $\downarrow$ & capacity $R^2$ $\uparrow$ & fraction NMSE $\downarrow$ & fraction corr. $\uparrow$ \\",
    r"\midrule",
]

for benchmark, label in labels.items():
    block = [row for row in rows if row["benchmark"] == benchmark]
    ranks = {key: ranked_values(block, key, higher) for key, higher in METRICS.items()}
    for index, row in enumerate(block):
        if row["input_class"] == "Deployable input":
            input_label = "Deployable " + row["input"]
        else:
            input_label = "Privileged " + row["input"]
        out.append(
            f"{label if index == 0 else ''} & {input_label} & "
            f"{fmt(row, 'allocation_mse', 1000.0, *ranks['allocation_mse'])} & "
            f"{fmt(row, 'capacity_mse', 1000.0, *ranks['capacity_mse'])} & "
            f"{fmt(row, 'capacity_r2', 1.0, *ranks['capacity_r2'])} & "
            f"{fmt(row, 'fraction_nmse', 1.0, *ranks['fraction_nmse'])} & "
            f"{fmt(row, 'fraction_mean_correlation', 1.0, *ranks['fraction_mean_correlation'])} "
            + r"\\"
        )
    out.append(r"\midrule")
out[-1] = r"\bottomrule"
out += [r"\end{tabular}", r"\end{table}"]
Path("paper_outputs/tables/table_nrgd_geometry_sketch.tex").write_text("\n".join(out) + "\n")
