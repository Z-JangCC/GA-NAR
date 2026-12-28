"""Publication figure for five-benchmark GA-NRL geometry and routing."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(root: str = "results/ga_nrl_five", output: str = "paper_outputs/five_benchmark_ga_nrl_figure") -> int:
    rows = list(csv.DictReader((Path(root) / "allocation_router.csv").open(newline="")))
    order = ["synthetic", "ieee118_rich", "coupled_duffing", "allen_cahn_2d", "shallow_water_2d"]
    labels = ["Synthetic", "IEEE-118\nrich", "Duffing", "Allen–Cahn", "Shallow\nwater"]
    means, errors, ranks, capacities = [], [], [], []
    for name in order:
        values = np.asarray([float(row["allocation_mse"]) for row in rows if row["benchmark"] == name])
        means.append(values.mean()); errors.append(values.std(ddof=1)); ranks.append(int(next(row["rank"] for row in rows if row["benchmark"] == name))); capacities.append(float(next(row["mean_capacity"] for row in rows if row["benchmark"] == name)))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.5, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.arange(len(order))
    bars = axes[0].bar(x, means, yerr=errors, capsize=4, color="#0F4D92", edgecolor="black", linewidth=0.8)
    axes[0].set_xticks(x, labels); axes[0].set_ylabel("Allocation MSE"); axes[0].set_title("Router target error across seeds")
    axes[0].grid(axis="y", color="#CFCECE", alpha=0.45)
    axes[1].bar(x, ranks, color="#42949E", edgecolor="black", linewidth=0.8)
    axes[1].plot(x, np.asarray(capacities) * 10, "o-", color="#B64342", linewidth=2, label="mean capacity × 10")
    axes[1].set_xticks(x, labels); axes[1].set_ylabel("Effective rank / scaled capacity"); axes[1].set_title("Physical geometry complexity")
    axes[1].legend(frameon=False); axes[1].grid(axis="y", color="#CFCECE", alpha=0.45)
    fig.tight_layout(pad=1.5)
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight"); fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight"); fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig); return 0


if __name__ == "__main__":
    raise SystemExit(main())
