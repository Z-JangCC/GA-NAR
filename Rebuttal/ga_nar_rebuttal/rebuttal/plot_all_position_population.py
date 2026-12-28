"""Plot every validation gate position for selected V23 activation cases."""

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
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch

from rebuttal.plot_high_effect_population import select_case
from rebuttal.plot_layer_activation_modulation import CONFIG, ROOT


OUTPUT = ROOT / "outputs/figures/activation_response_v23_all_positions"


def equal_count_rms(gate: np.ndarray, change: np.ndarray):
    edges = np.unique(np.quantile(gate, np.linspace(0, 1, 27)))
    bin_count = len(edges) - 1
    bin_index = np.searchsorted(edges[1:-1], gate, side="right")
    counts = np.bincount(bin_index, minlength=bin_count)
    squared_sum = np.bincount(bin_index, weights=change.astype(np.float64) ** 2,
                              minlength=bin_count)
    rms = np.sqrt(squared_sum / counts)
    centers = np.asarray([np.median(gate[bin_index == index])
                          for index in range(bin_count)])
    keep = counts >= 100
    return centers[keep], rms[keep], counts[keep]


def plot_case(name: str, winner: dict, output: Path) -> list[dict]:
    summaries = []
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 4, figsize=(17.4, 5.7))
        fig.subplots_adjust(left=0.065, right=0.91, top=0.95, bottom=0.31,
                            wspace=0.29)
        density = None
        for ax, dist, summary in zip(axes, winner["distributions"], winner["summaries"]):
            gate, change = dist["gate"], dist["change"]
            y_scale = max(summary["p95_absolute_change"] / 5, 1e-7)
            transformed_gate = np.arcsinh(gate)
            transformed_change = np.arcsinh(change / y_scale)
            density = ax.hexbin(transformed_gate, transformed_change,
                                gridsize=43, mincnt=1, cmap="Blues",
                                norm=LogNorm(vmin=1, vmax=4000), zorder=1)
            centers, rms, bin_positions = equal_count_rms(gate, change)
            ax.plot(np.arcsinh(centers), np.arcsinh(rms / y_scale),
                    color="#922D2C", lw=3.0, zorder=4)
            ax.set_xlim(float(transformed_gate.min()), float(transformed_gate.max()))
            ax.set_ylim(float(min(transformed_change.min(), 0)),
                        float(max(transformed_change.max(), 0)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{np.sinh(value):.2g}"))
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda value, _, scale=y_scale: f"{scale * np.sinh(value):.2g}"))
            ax.set_xlabel("Base preactivation z")
            layer_rms = float(np.sqrt(np.mean(change.astype(np.float64) ** 2)))
            panel = ax.get_position()
            fig.text((panel.x0 + panel.x1) / 2, 0.16,
                     f"Layer {summary['layer']}", ha="center", va="center",
                     fontsize=12, fontweight="bold")
            summaries.append({**summary,
                              "rms_activation_change": layer_rms,
                              "minimum_signed_change": float(change.min()),
                              "maximum_signed_change": float(change.max()),
                              "gate_min": float(gate.min()),
                              "gate_max": float(gate.max()),
                              "display_y_asinh_scale": y_scale,
                              "positions_in_distribution": int(len(gate)),
                              "rms_curve": {"gate_bin_center": centers.tolist(),
                                            "rms": rms.tolist(),
                                            "positions_per_bin": bin_positions.astype(int).tolist()}})
        axes[0].set_ylabel("Signed change / RMS magnitude")
        colorbar_axis = fig.add_axes([0.93, 0.32, 0.012, 0.62])
        fig.colorbar(density, cax=colorbar_axis, label="Positions / bin")
        fig.legend(handles=[
            Patch(facecolor="#0F4D92", label="All positions"),
            Line2D([0], [0], color="#922D2C", lw=3.0, label="Binned RMS change"),
        ], loc="center", bbox_to_anchor=(0.5, 0.06), ncol=2, frameon=False)
        stem = output / f"{name}_all_positions_layers"
        for extension in ("png", "pdf", "svg"):
            fig.savefig(stem.with_suffix(f".{extension}"), dpi=300, facecolor="white")
        plt.close(fig)
    return summaries


def main() -> None:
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
        summaries = plot_case(name, winner, args.output)
        report = {
            **winner["source"],
            "checkpoint_selection_rule": "Among available V23 systems and seeds for this activation, maximize the minimum four-layer full-validation P95 absolute activation-output change",
            "candidate_cases": candidates,
            "position_selection_rule": "None: every validation sample-neuron gate position in the chosen checkpoint contributes to the density and summary curves",
            "plotted_quantity": "Signed f(z+delta(x))-f(z); SwiGLU includes value branch",
            "summary_curves": "One equal-count-binned root-mean-square of signed activation changes, sqrt(mean(change^2))",
            "axes": "X is base preactivation z, Y is signed activation-output change; both use an asinh display with original-value tick labels and full observed ranges",
            "layers": summaries,
            "interpretation_boundary": "All positions of one selected checkpoint per activation; not all checkpoints pooled, and not evidence of increased global nonlinearity or geometry causality",
        }
        (args.output / f"{name}_all_positions_analysis.json").write_text(
            json.dumps(report, indent=2) + "\n",
        )
        print(f"{name}: {winner['system']} seed {winner['seed']}, "
              f"positions/layer {[row['positions_in_distribution'] for row in summaries]}", flush=True)


if __name__ == "__main__":
    main()
