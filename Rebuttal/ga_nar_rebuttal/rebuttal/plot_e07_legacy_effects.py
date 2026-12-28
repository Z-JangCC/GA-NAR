"""Plot all 18 legacy replay cells without mixing in H7 control outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")
SYSTEM_LABELS = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto-64",
                 "nonlinear_heat_fem": "Heat FEM"}
ACTIVATION_LABELS = {"relu": "ReLU", "gelu": "GELU", "silu": "SiLU",
                     "mish": "Mish", "softplus": "Softplus", "swiglu": "SwiGLU"}
COLORS = {"ieee118_acpf": "#0F4D92", "kuramoto64": "#42949E",
          "nonlinear_heat_fem": "#B64342"}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(csv_path: Path, summary_path: Path, output: Path) -> dict:
    csv_path, summary_path, output = csv_path.resolve(), summary_path.resolve(), output.resolve()
    with csv_path.open(newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    summary = json.loads(summary_path.read_text())
    indexed = {(row["system"], row["activation"]): row for row in source_rows}
    if (len(source_rows) != 18 or len(indexed) != 18 or
            any((system, activation) not in indexed for system in SYSTEMS for activation in ACTIVATIONS) or
            summary["h7_selected"]["settings"] != 7 or
            summary["h7_unselected"]["settings"] != 11):
        raise ValueError("E07 18-cell coverage inputs are incomplete")
    points = []
    for system in SYSTEMS:
        for activation in ACTIVATIONS:
            source = indexed[(system, activation)]
            if source["seeds"] != "0;1;2":
                raise ValueError(f"incomplete paired seeds: {system}/{activation}")
            points.append({"system": system, "activation": activation,
                           "h7_selected": source["selected_h7"] == "True",
                           "mse_mean_pct": 100 * float(source["main_paired_mse_reduction_mean"]),
                           "mse_sd_pct": 100 * float(source["main_paired_mse_reduction_sample_sd"]),
                           "mse_seed_wins": int(source["main_mse_seed_wins"]),
                           "residual_mean_pct": 100 * float(source["main_replayed_residual_reduction_mean"]),
                           "residual_sd_pct": 100 * float(source["main_replayed_residual_reduction_sample_sd"]),
                           "residual_seed_wins": int(source["main_residual_seed_wins"])})
    if sum(point["h7_selected"] for point in points) != 7:
        raise ValueError("H7 selection count differs from source summary")
    plt.rcParams.update({"font.family": "DejaVu Sans",
                         "font.size": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": 0.9,
                         "legend.frameon": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 9.2), sharey=True)
    ypos = np.arange(len(points))[::-1]
    labels = [f"{SYSTEM_LABELS[p['system']]}  /  {ACTIVATION_LABELS[p['activation']]}"
              for p in points]
    for ax, field, sd_field, win_field, title in (
            (axes[0], "mse_mean_pct", "mse_sd_pct", "mse_seed_wins", "Test MSE reduction"),
            (axes[1], "residual_mean_pct", "residual_sd_pct", "residual_seed_wins",
             "Physical residual reduction")):
        ax.axvline(0, color="#666666", linewidth=0.9, zorder=0)
        for index, point in enumerate(points):
            color = COLORS[point["system"]]
            face = color if point["h7_selected"] else "white"
            value = point[field]
            ax.errorbar(value, ypos[index], xerr=point[sd_field], fmt="none",
                        ecolor=color, elinewidth=1.15, capsize=2, zorder=2)
            ax.scatter(value, ypos[index], s=43, facecolor=face,
                       edgecolor=color, linewidth=1.3, zorder=3)
            if field == "residual_mean_pct" and point[win_field] < 3:
                ax.annotate(f"{point[win_field]}/3", (value, ypos[index]),
                            xytext=(6, -8), textcoords="offset points",
                            fontsize=8, color=color)
        for boundary in (5.5, 11.5):
            ax.axhline(boundary, color="#d7d7d7", linewidth=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xscale("symlog", linthresh=1.0, linscale=1.0)
        ax.set_xlim(-5, 120)
        ax.set_xticks([-3, -1, 0, 1, 3, 10, 30, 100])
        ax.set_xticklabels(["-3", "-1", "0", "1", "3", "10", "30", "100"])
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.6, zorder=0)
        ax.set_xlabel("Paired reduction (%)  |  symmetric log scale")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].tick_params(axis="y", length=0, pad=8, labelleft=True)
    axes[1].tick_params(axis="y", length=0, labelleft=False)
    axes[0].set_ylim(-0.8, len(points) - 0.2)
    legend = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#0F4D92",
                     markeredgecolor="#0F4D92", markersize=7, label="H7 selected (7)"),
              Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                     markeredgecolor="#0F4D92", markersize=7, label="Not selected (11)")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.52, 0.955),
               ncol=2, fontsize=9)
    fig.text(0.5, 0.018,
             "Legacy main-checkpoint replay; mean +/- sample SD across paired seeds 0, 1, 2. "
             "H7 fill marks selection only; no mechanism attribution. Labels show residual wins when <3/3.",
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout(rect=(0.015, 0.045, 0.995, 0.925), pad=1.3, w_pad=2.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output.with_suffix("." + extension), dpi=300,
                    bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    report = {"status": "E07_LEGACY_REPLAY_FIGURE_NOT_NEW_METHOD",
              "settings": len(points), "h7_selected": 7, "h7_unselected": 11,
              "metric_units": "paired percentage reduction; positive means adapter lower than matched baseline",
              "error_bars": "sample SD across three paired seed-level reductions",
              "axis_scale": "symmetric logarithmic with linear threshold 1 percentage point",
              "negative_residual_settings": [f"{p['system']}/{p['activation']}" for p in points
                                             if p["residual_mean_pct"] < 0],
              "residual_not_all_seed_wins": [f"{p['system']}/{p['activation']}" for p in points
                                                 if p["residual_seed_wins"] < 3],
              "source_coverage_csv_sha256": sha(csv_path),
              "source_coverage_json_sha256": sha(summary_path),
              "plot_code_sha256": sha(Path(__file__)),
              "points": points,
              "artifacts": {extension: sha(output.with_suffix("." + extension))
                            for extension in ("pdf", "svg", "png")},
              "claim_boundary": "Historical LEGACY_MAIN_RIDGE checkpoint replay. H7 selection is a coverage label only; no paper-faithful or geometry-causal claim."}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coverage-csv", type=Path, required=True)
    parser.add_argument("--coverage-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.coverage_csv, args.coverage_json, args.out)
    print(json.dumps({key: report[key] for key in (
        "status", "settings", "h7_selected", "h7_unselected",
        "negative_residual_settings", "residual_not_all_seed_wins",
        "artifacts")}, indent=2))


if __name__ == "__main__":
    main()
