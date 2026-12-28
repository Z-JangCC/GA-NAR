"""Plot population gate effects and same-weight input-path responses for V23."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.plot_layer_activation_modulation import (
    CONFIG, ROOT, RUNS, SETTINGS, WORKSPACE, activation, sha256,
)
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


OUTPUT = ROOT / "outputs/figures/activation_response_v23_population"
GRAY = "#4D4D4D"
BLUE = "#0F4D92"
RED = "#B64342"


def load_case(name: str, system: str, seed: int):
    config = json.loads(CONFIG.read_text())
    arrays, dataset, _, _, _, _, projector, _ = load_assets(
        WORKSPACE, ROOT, config, system, "physics_true", seed,
    )
    checkpoint = RUNS / system / name / "physics_true" / str(seed) / "checkpoint.pt"
    metrics = json.loads(checkpoint.with_name("metrics.json").read_text())
    if metrics["source_hashes"]["checkpoint"] != sha256(checkpoint):
        raise ValueError(f"checkpoint hash mismatch: {checkpoint}")
    if metrics["source_hashes"]["dataset"] != sha256(dataset):
        raise ValueError(f"dataset hash mismatch: {dataset}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (payload["system"], payload["activation"], payload["variant"], payload["seed"]) != (
        system, name, "physics_true", seed
    ):
        raise ValueError(f"checkpoint metadata mismatch: {checkpoint}")
    model = PaperFaithfulGANR(
        arrays["q"].shape[1], arrays["z"].shape[1], projector, name,
        adapter_scale=config["training"]["adapter_scale"],
    ).eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    provenance = {
        "activation": name, "system": system, "seed": seed,
        "split": "validation", "protocol": metrics["protocol_id"],
        "geometry_gate_certified": metrics["appendix_j_certified"],
        "checkpoint": str(checkpoint.relative_to(WORKSPACE)),
        "checkpoint_sha256": sha256(checkpoint),
        "dataset": str(dataset.relative_to(WORKSPACE)),
        "dataset_sha256": sha256(dataset),
        "source_model": "rebuttal.model.PaperFaithfulGANR",
    }
    return arrays, np.asarray(projector), model, provenance


def standardized_validation(arrays: dict) -> tuple[np.ndarray, np.ndarray]:
    ids = arrays["val"].astype(int)
    x = ((arrays["q"][ids] - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
    return ids, x


def population_data(name: str, model: PaperFaithfulGANR, x: np.ndarray,
                    batch_size: int) -> tuple[list[dict], list[dict]]:
    collected = [{"gate": [], "change": [], "crossing": []}
                 for _ in model.backbone.blocks]
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            model(torch.from_numpy(x[start:start + batch_size]), return_diagnostics=True)
            diagnostics = model.last_diagnostics
            if diagnostics is None or len(diagnostics) != len(collected):
                raise ValueError("active layerwise diagnostics unavailable")
            for layer, entry in enumerate(diagnostics):
                base, adapted = entry["base_gate"], entry["modulated_gate"]
                if not torch.allclose(base + entry["modulation"], adapted, atol=1e-6, rtol=1e-6):
                    raise ValueError(f"layer {layer + 1}: modulation does not match gate")
                value = entry["value"] if name == "swiglu" else 1.0
                change = (activation(name, adapted) - activation(name, base)) * value
                crossing = ((base <= 0) & (adapted > 0)) | ((base > 0) & (adapted <= 0))
                collected[layer]["gate"].append(base.flatten().numpy().copy())
                collected[layer]["change"].append(change.flatten().numpy().copy())
                collected[layer]["crossing"].append(crossing.flatten().numpy().copy())
    distributions = []
    summaries = []
    for layer, item in enumerate(collected):
        gate = np.concatenate(item["gate"])
        change = np.concatenate(item["change"])
        crossing = np.concatenate(item["crossing"])
        if not np.isfinite(gate).all() or not np.isfinite(change).all():
            raise ValueError(f"nonfinite population values at layer {layer + 1}")
        distributions.append({"gate": gate, "change": change})
        summaries.append({
            "layer": layer + 1, "evaluated_neuron_positions": len(gate),
            "mean_absolute_change": float(np.abs(change).mean()),
            "median_absolute_change": float(np.median(np.abs(change))),
            "p95_absolute_change": float(np.quantile(np.abs(change), 0.95)),
            "p99_absolute_change": float(np.quantile(np.abs(change), 0.99)),
            "relu_zero_crossing_fraction": float(crossing.mean()) if name == "relu" else None,
        })
    return distributions, summaries


def binned_quantiles(gate: np.ndarray, change: np.ndarray,
                     lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(lo, hi, 27)
    centers, q10, median, q90 = [], [], [], []
    minimum_count = max(100, int(0.002 * len(gate)))
    for left, right in zip(edges[:-1], edges[1:]):
        values = change[(gate >= left) & (gate < right)]
        if len(values) < minimum_count:
            continue
        centers.append((left + right) / 2)
        low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
        q10.append(low)
        median.append(middle)
        q90.append(high)
    return (np.asarray(centers), np.asarray(q10), np.asarray(median), np.asarray(q90))


def plot_population(name: str, system: str, seed: int, distributions: list[dict],
                    summaries: list[dict], output: Path) -> None:
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 4, figsize=(17.2, 5.3), sharey=False)
        fig.subplots_adjust(left=0.06, right=0.91, top=0.77, bottom=0.22, wspace=0.3)
        for ax, dist, summary in zip(axes, distributions, summaries):
            gate, change = dist["gate"], dist["change"]
            xlo = max(-3.0, float(np.quantile(gate, 0.005)))
            xhi = min(3.0, float(np.quantile(gate, 0.995)))
            in_window = (gate >= xlo) & (gate <= xhi)
            summary["gate_window_fraction"] = float(in_window.mean())
            summary["gate_view_limits"] = [xlo, xhi]
            if in_window.sum() < 100:
                raise ValueError(f"too few gate positions in display window: {name}")
            ylo, yhi = np.quantile(change[in_window], [0.005, 0.995])
            if yhi - ylo < 1e-12:
                ylo -= 1e-6
                yhi += 1e-6
            selection = in_window & (change >= ylo) & (change <= yhi)
            density = ax.hexbin(gate[selection], change[selection], gridsize=42,
                                mincnt=1, norm=LogNorm(vmin=1, vmax=2000), cmap="Blues")
            centers, q10, median, q90 = binned_quantiles(gate, change, xlo, xhi)
            ax.fill_between(centers, q10, q90, color=RED, alpha=0.2,
                            label="10-90% interval")
            ax.plot(centers, median, color=RED, lw=2.2, label="Median")
            ax.axhline(0, color=GRAY, lw=0.8, ls="--")
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
            ax.set_title(f"Layer {summary['layer']}", loc="left", fontweight="bold")
            ax.set_xlabel("Base preactivation z")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
            note = (f"P95 |change| = {summary['p95_absolute_change']:.3g}"
                    f"\nIn view = {100 * summary['gate_window_fraction']:.1f}%")
            if name == "relu":
                note += f"\nZero-crossing = {100 * summary['relu_zero_crossing_fraction']:.2f}%"
            ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        axes[0].set_ylabel("Actual activation change")
        fig.colorbar(density, ax=axes, fraction=0.025, pad=0.015, label="Neuron positions / bin")
        fig.suptitle(f"{name.upper()}: population activation change across four layers",
                     x=0.06, y=0.97, ha="left", fontsize=16, fontweight="bold")
        fig.text(0.06, 0.875, f"{system}  |  seed {seed}  |  all validation samples and gate neurons",
                 fontsize=10, color="#555555")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.91, 0.89),
                   frameon=False, ncol=2)
        fig.text(0.06, 0.08, "Layer-specific gate views: P0.5-P99.5 within [-3, 3];"
                 " vertical views: central 99%. Summaries use all positions. SwiGLU includes the value branch.",
                 fontsize=9, color="#555555")
        stem = output / f"{name}_population_layers"
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, facecolor="white")
        plt.close(fig)


def input_paths(name: str, model: PaperFaithfulGANR, ids: np.ndarray,
                x: np.ndarray, projector: np.ndarray) -> list[dict]:
    origin = x[0]
    identity = np.eye(x.shape[1], dtype=np.float32)
    paths = []
    original_scale = model.adapter_scale
    with torch.no_grad():
        for label, matrix in (("dominant", projector.astype(np.float32)),
                              ("complement", identity - projector.astype(np.float32))):
            displacement = (x[1:] - origin) @ matrix.T
            norms = np.linalg.norm(displacement, axis=1)
            median_norm = np.median(norms)
            partner_position = 1 + int(np.argmin(np.abs(norms - median_norm)))
            direction = (x[partner_position] - origin) @ matrix.T
            t = np.linspace(0, 1, 121, dtype=np.float32)
            line = torch.from_numpy(origin[None, :] + t[:, None] * direction[None, :])
            model.adapter_scale = 0.0
            zero = model(line).numpy().copy()
            if not np.allclose(zero, model.backbone(line).numpy(), atol=1e-6, rtol=1e-6):
                raise ValueError("zero-modulation model does not match its same-weight backbone")
            model.adapter_scale = original_scale
            full = model(line).numpy().copy()
            gap = full - zero
            incremental_gap = gap - gap[:1]
            output_index = int(np.argmax(np.max(np.abs(incremental_gap), axis=0)))
            paths.append({
                "subspace": label, "origin_sample_index": int(ids[0]),
                "partner_sample_index": int(ids[partner_position]),
                "partner_validation_position": partner_position,
                "direction_norm": float(np.linalg.norm(direction)),
                "partner_projected_distance_percentile": float(
                    (norms <= norms[partner_position - 1]).mean()),
                "output_coordinate": output_index,
                "output_coordinate_rule": "largest absolute variation in the on-minus-off gap relative to t=0 among output coordinates",
                "t": t.tolist(),
                "prediction_on": full[:, output_index].tolist(),
                "prediction_off": zero[:, output_index].tolist(),
                "signed_gap": gap[:, output_index].tolist(),
                "rms_gap_all_outputs": np.sqrt(np.mean(gap ** 2, axis=1)).tolist(),
                "max_absolute_incremental_gap_selected_coordinate": float(
                    np.max(np.abs(incremental_gap[:, output_index]))),
                "max_rms_gap_all_outputs": float(np.max(np.sqrt(np.mean(gap ** 2, axis=1)))),
            })
    return paths


def plot_paths(name: str, system: str, seed: int, paths: list[dict], output: Path) -> None:
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8), sharex="col",
                                 gridspec_kw={"height_ratios": [2.5, 1.2]})
        fig.subplots_adjust(left=0.09, right=0.97, top=0.72, bottom=0.15,
                            wspace=0.22, hspace=0.18)
        for col, path in enumerate(paths):
            t = np.asarray(path["t"])
            top, bottom = axes[:, col]
            top.plot(t, path["prediction_off"], color=GRAY, lw=2.1, ls="--",
                     label="Modulation off")
            top.plot(t, path["prediction_on"], color=BLUE, lw=2.3,
                     label="GA-NAR on")
            top.set_title(f"{path['subspace'].title()} subspace  |  output {path['output_coordinate']}",
                          loc="left", fontsize=11, fontweight="bold")
            top.set_ylabel("Standardized prediction")
            top.grid(axis="y", color="#E6E6E6", lw=0.6)
            bottom.axhline(0, color="#999999", lw=0.8)
            bottom.plot(t, path["signed_gap"], color=RED, lw=2,
                        label="Selected output: on - off")
            bottom.plot(t, path["rms_gap_all_outputs"], color="#16836D", lw=1.7,
                        label="RMS gap, all outputs")
            bottom.set_ylabel("Prediction gap")
            bottom.set_xlabel("Input path position t")
            bottom.grid(axis="y", color="#E6E6E6", lw=0.6)
            bottom.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        fig.suptitle(f"{name.upper()}: same-weight prediction response along input paths",
                     x=0.09, y=0.965, ha="left", fontsize=15, fontweight="bold")
        fig.text(0.09, 0.88, f"{system}  |  seed {seed}  |  first validation sample as origin",
                 fontsize=10, color="#555555")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
                   bbox_to_anchor=(0.97, 0.86), ncol=2, frameon=False)
        fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="upper right",
                   bbox_to_anchor=(0.97, 0.80), ncol=2, frameon=False)
        fig.text(0.09, 0.075, "Each path uses a validation displacement projected into one subspace."
                 " Off = adapter scale 0 with identical weights.",
                 fontsize=9, color="#555555")
        fig.text(0.09, 0.045, "Output coordinate selected for visible gap variation;"
                 " green line covers all outputs. Paths may leave the data manifold.",
                 fontsize=9, color="#555555")
        stem = output / f"{name}_input_paths"
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, facecolor="white")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, system in SETTINGS.items():
        arrays, projector, model, provenance = load_case(name, system, args.seed)
        ids, x = standardized_validation(arrays)
        distributions, summaries = population_data(name, model, x, args.batch_size)
        plot_population(name, system, args.seed, distributions, summaries, args.output)
        paths = input_paths(name, model, ids, x, projector)
        plot_paths(name, system, args.seed, paths, args.output)
        provenance.update({
            "validation_samples": len(ids),
            "population_definition": "Per observed gate position, f(z+delta(x))-f(z); SwiGLU includes its value branch",
            "population_plot_clipping": "Per-layer gate P0.5-P99.5 intersected with [-3,3], then central 99% of signed changes in that window; summaries use all positions",
            "population_layers": summaries,
            "path_definition": "x(t)=x0+t P(x1-x0), 0<=t<=1, with x1 chosen nearest the median projected distance among validation samples",
            "path_comparison": "Same checkpoint and weights, original adapter_scale versus adapter_scale=0",
            "path_output_units": "standardized target coordinates",
            "paths": paths,
            "scope": "Exploratory descriptive visualization; geometry gate uncertified; input paths may leave the data manifold",
        })
        (args.output / f"{name}_analysis.json").write_text(json.dumps(provenance, indent=2) + "\n")
        print(f"{name}: {system}, positions/layer {summaries[0]['evaluated_neuron_positions']}, "
              f"path max RMS gaps {[round(p['max_rms_gap_all_outputs'], 6) for p in paths]}",
              flush=True)


if __name__ == "__main__":
    main()
