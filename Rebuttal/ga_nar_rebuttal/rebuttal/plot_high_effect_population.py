"""Plot high-response validation positions with full-population context."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import torch

from rebuttal.plot_layer_activation_modulation import CONFIG, ROOT
from rebuttal.plot_population_nonlinearity import (
    binned_quantiles, load_case, population_data, standardized_validation,
)


OUTPUT = ROOT / "outputs/figures/activation_response_v23_high_effect"
TOP_FRACTION = 0.05


def select_case(name: str, systems: list[str], seeds: list[int], batch_size: int):
    candidates = []
    winner = None
    for system in systems:
        for seed in seeds:
            arrays, _, model, source = load_case(name, system, seed)
            sample_ids, x = standardized_validation(arrays)
            distributions, summaries = population_data(name, model, x, batch_size)
            weakest_layer_p95 = min(row["p95_absolute_change"] for row in summaries)
            candidate = {
                "system": system, "seed": seed,
                "layer_p95_absolute_change": [row["p95_absolute_change"] for row in summaries],
                "minimum_layer_p95_absolute_change": weakest_layer_p95,
            }
            candidates.append(candidate)
            if winner is None or weakest_layer_p95 > winner["criterion"]:
                winner = {
                    "criterion": weakest_layer_p95,
                    "system": system, "seed": seed, "source": source,
                    "sample_ids": sample_ids, "distributions": distributions,
                    "summaries": summaries,
                }
    return winner, candidates


def high_effect_layers(distributions: list[dict], summaries: list[dict]):
    selected = []
    records = []
    for dist, summary in zip(distributions, summaries):
        gate, change = dist["gate"], dist["change"]
        threshold = float(np.quantile(np.abs(change), 1 - TOP_FRACTION))
        keep = np.abs(change) >= threshold
        if not keep.any() or threshold <= 0:
            raise ValueError("high-effect threshold is empty or zero")
        picked_gate, picked_change = gate[keep], change[keep]
        selected.append({"gate": picked_gate, "change": picked_change})
        records.append({
            **summary,
            "selected_threshold_absolute_change": threshold,
            "selected_neuron_positions": int(keep.sum()),
            "selected_fraction": float(keep.mean()),
            "selected_positive_fraction": float((picked_change > 0).mean()),
            "selected_median_absolute_change": float(np.median(np.abs(picked_change))),
            "selected_gate_quantiles": np.quantile(picked_gate, [0.005, 0.5, 0.995]).tolist(),
            "selected_change_quantiles": np.quantile(picked_change, [0.005, 0.5, 0.995]).tolist(),
            "selected_absolute_change_quantiles": np.quantile(
                np.abs(picked_change), [0.005, 0.5, 0.995],
            ).tolist(),
        })
    return selected, records


def plot_case(name: str, winner: dict, selected: list[dict], records: list[dict], output: Path):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 4, figsize=(17.4, 6.2))
        fig.subplots_adjust(left=0.06, right=0.91, top=0.71, bottom=0.20, wspace=0.29)
        density = None
        for ax, picked, record in zip(axes, selected, records):
            gate, change = picked["gate"], np.abs(picked["change"])
            xlo, xhi = np.quantile(gate, [0.005, 0.995])
            yhi = float(np.quantile(change, 0.995)) * 1.06
            if yhi <= 0:
                raise ValueError("selected effects have no nonzero range")
            xpad = 0.03 * (xhi - xlo)
            xlo, xhi = xlo - xpad, xhi + xpad
            foreground = ((gate >= xlo) & (gate <= xhi) &
                          (change <= yhi))
            density = ax.hexbin(gate[foreground], change[foreground],
                                gridsize=38, mincnt=1, cmap="Blues",
                                norm=LogNorm(vmin=1, vmax=300), zorder=2)
            centers, q10, median, q90 = binned_quantiles(gate, change, xlo, xhi)
            ax.fill_between(centers, q10, q90, color="#B64342", alpha=0.18, zorder=3)
            ax.plot(centers, median, color="#B64342", lw=2.1, zorder=4)
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(0, yhi)
            ax.set_title(f"Layer {record['layer']}", loc="left", fontweight="bold")
            ax.set_xlabel("Base preactivation z")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
            ax.text(0.03, 0.96,
                    f"Top {100 * TOP_FRACTION:.0f}% threshold\n|change| >= {record['selected_threshold_absolute_change']:.3g}",
                    transform=ax.transAxes, va="top", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88})
        axes[0].set_ylabel("Absolute activation change")
        fig.colorbar(density, ax=axes, fraction=0.025, pad=0.012,
                     label="Selected positions / bin")
        fig.suptitle(f"{name.upper()}: high-response positions across four layers",
                     x=0.06, y=0.97, ha="left", fontsize=16, fontweight="bold")
        fig.text(0.06, 0.87,
                 f"{winner['system']}  |  seed {winner['seed']}  |  validation top 5% per layer",
                 fontsize=10, color="#555555")
        fig.legend(handles=[
            Patch(facecolor="#0F4D92", label="Top 5% |change|"),
            Line2D([0], [0], color="#B64342", lw=2.1, label="Median |change|"),
            Patch(facecolor="#B64342", alpha=0.2, label="10-90% |change|"),
        ], loc="upper right", bbox_to_anchor=(0.91, 0.84), ncol=3, frameon=False)
        fig.text(0.06, 0.08,
                 "Each layer selects its own strongest 5% of validation gate positions;"
                 " axes are independently scaled. These are selected extremes, not typical effects.",
                 fontsize=9, color="#555555")
        stem = output / f"{name}_high_effect_layers"
        for extension in ("png", "pdf", "svg"):
            fig.savefig(stem.with_suffix(f".{extension}"), dpi=300, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text())
    by_activation = {}
    for system, activations in config["systems"].items():
        for name in activations:
            by_activation.setdefault(name, []).append(system)
    for name in ("relu", "gelu", "softplus", "swiglu"):
        winner, candidates = select_case(name, by_activation[name], config["seeds"], args.batch_size)
        selected, records = high_effect_layers(winner["distributions"], winner["summaries"])
        plot_case(name, winner, selected, records, args.output)
        report = {
            **winner["source"],
            "selection_scope": "All available V23 systems and seeds for this activation, physics_true variant, validation split only",
            "case_selection_rule": "Maximize the minimum across four layers of full-population P95 absolute activation-output change",
            "candidate_cases": candidates,
            "selected_fraction_target_per_layer": TOP_FRACTION,
            "position_selection_rule": "Within each layer, select validation sample-neuron gate positions at or above the 95th percentile of absolute activation-output change",
            "summary_curves": "Within selected positions, one binned median and 10th-90th percentile band of absolute activation-output change",
            "activation_change_definition": "f(z+delta(x))-f(z); SwiGLU includes the value-branch factor",
            "plotted_quantity": "Absolute value of activation_change_definition; direction is not shown",
            "axes": "Per-panel x central 99% of selected gate values; y from zero to 1.06 times selected absolute-change P99.5; independently scaled",
            "population_layers": records,
            "interpretation_boundary": "Selected high-effect positions and selected checkpoint; not representative of all positions, and not evidence of increased global nonlinearity or geometry causality",
        }
        (args.output / f"{name}_high_effect_analysis.json").write_text(
            json.dumps(report, indent=2) + "\n",
        )
        print(f"{name}: {winner['system']} seed {winner['seed']}, "
              f"min layer P95 {winner['criterion']:.6g}, "
              f"selected positions/layer {[row['selected_neuron_positions'] for row in records]}",
              flush=True)


if __name__ == "__main__":
    main()
