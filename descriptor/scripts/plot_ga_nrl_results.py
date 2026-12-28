"""Publication-style summary figure for the allocation-only study."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {"blue": "#0F4D92", "teal": "#42949E", "green": "#8BCF8B", "red": "#B64342", "gray": "#CFCECE"}


def main(root: str = "results/ga_nrl", output: str = "paper_outputs/ga_nrl_allocation_figure") -> int:
    root_path = Path(root)
    rows = list(csv.DictReader((root_path / "allocation_router.csv").open(newline="")))
    benchmarks = ["synthetic", "ieee118"]
    mse = {b: np.asarray([float(r["allocation_mse"]) for r in rows if r["benchmark"] == b]) for b in benchmarks}
    capacities = {b: float(next(r["mean_capacity"] for r in rows if r["benchmark"] == b)) for b in benchmarks}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.6, "svg.fonttype": "none"})
    ax = axes[0]
    positions = np.arange(len(benchmarks))
    for index, benchmark in enumerate(benchmarks):
        values = mse[benchmark]
        ax.scatter(np.full(values.shape, positions[index]), values, s=55, color=PALETTE["blue"], edgecolor="black", linewidth=0.5, zorder=3)
        ax.hlines(values.mean(), positions[index] - 0.18, positions[index] + 0.18, color=PALETTE["red"], linewidth=2.2)
    ax.set_xticks(positions, ["Synthetic", "IEEE-118"])
    ax.set_ylabel("Allocation MSE")
    ax.set_title("Router accuracy across seeds")
    ax.grid(axis="y", color=PALETTE["gray"], alpha=0.35, linewidth=0.8)
    ax = axes[1]
    bars = ax.bar(positions, [capacities[b] for b in benchmarks], color=[PALETTE["blue"], PALETTE["teal"]], edgecolor="black", linewidth=1.1)
    ax.set_xticks(positions, ["Synthetic", "IEEE-118"])
    ax.set_ylabel("Mean total capacity")
    ax.set_ylim(0, 0.6)
    ax.set_title("Physical capacity demand")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=11)
    ax.grid(axis="y", color=PALETTE["gray"], alpha=0.35, linewidth=0.8)
    fig.tight_layout(pad=1.5)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
