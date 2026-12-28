"""Find and plot the strongest observed V23 activation changes on validation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec

from rebuttal.model import PaperFaithfulGANR
from rebuttal.plot_layer_activation_modulation import (
    COLORS, CONFIG, ROOT, RUNS, SETTINGS, WORKSPACE, activation, sha256,
)
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


OUTPUT = ROOT / "outputs/figures/activation_modulation_v23_strong_cases"


def select_cases(name: str, system: str, seed: int, batch_size: int) -> tuple[list[dict], dict]:
    config = json.loads(CONFIG.read_text())
    arrays, dataset, _, _, _, _, projector, _ = load_assets(
        WORKSPACE, ROOT, config, system, "physics_true", seed)
    validation = arrays["val"].astype(int)
    run_dir = RUNS / system / name / "physics_true" / str(seed)
    checkpoint = run_dir / "checkpoint.pt"
    metrics = json.loads((run_dir / "metrics.json").read_text())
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
    torch.set_num_threads(1)
    best = [None] * len(model.backbone.blocks)
    scores = [[] for _ in best]
    with torch.no_grad():
        for start in range(0, len(validation), batch_size):
            ids = validation[start:start + batch_size]
            x = ((arrays["q"][ids] - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
            _, aux = model(torch.from_numpy(x), return_aux=True, return_diagnostics=True)
            diagnostics = model.last_diagnostics
            if diagnostics is None or len(diagnostics) != len(best):
                raise ValueError("active layerwise diagnostics unavailable")
            for layer, entry in enumerate(diagnostics):
                base = entry["base_gate"]
                modulated = entry["modulated_gate"]
                delta = entry["modulation"]
                if not torch.allclose(base + delta, modulated, atol=1e-6, rtol=1e-6):
                    raise ValueError(f"layer {layer + 1}: gate and modulation disagree")
                value = entry["value"] if name == "swiglu" else 1.0
                change = (activation(name, modulated) - activation(name, base)) * value
                absolute = change.abs()
                scores[layer].append(absolute.flatten().numpy().copy())
                flat_index = int(absolute.flatten().argmax())
                row, neuron = divmod(flat_index, absolute.shape[1])
                score = float(absolute[row, neuron])
                if best[layer] is None or score > best[layer]["observed_absolute_change"]:
                    best[layer] = {
                        "layer": layer + 1,
                        "sample_index": int(ids[row]),
                        "validation_position": start + row,
                        "neuron": neuron,
                        "base_gate": float(base[row, neuron]),
                        "modulation": float(delta[row, neuron]),
                        "modulated_gate": float(modulated[row, neuron]),
                        "value": float(value[row, neuron]) if name == "swiglu" else None,
                        "observed_signed_change": float(change[row, neuron]),
                        "observed_absolute_change": score,
                        "rho": float(aux["rho"][row]),
                        "pi": aux["pi"][row].tolist(),
                        "beta": aux["beta"][row].tolist(),
                    }
    for layer, case in enumerate(best):
        population = np.concatenate(scores[layer])
        case["validation_abs_change_median"] = float(np.median(population))
        case["validation_abs_change_p99"] = float(np.quantile(population, 0.99))
        case["validation_abs_change_p999"] = float(np.quantile(population, 0.999))
        case["evaluated_neuron_positions"] = int(population.size)
    provenance = {
        "activation": name, "system": system, "seed": seed,
        "sample_split": "validation", "validation_samples_scanned": len(validation),
        "selection_rule": "Per layer, argmax over validation samples and gate neurons of the absolute observed activation-output change; SwiGLU includes its value-branch factor. Ties keep first validation position and neuron.",
        "curve_definition": "Local frozen-modulation slice f(z) versus f(z + delta); SwiGLU multiplies both by the selected fixed value-branch neuron.",
        "scope": "Selected extreme examples, not typical effects or globally modified activation functions",
        "checkpoint": str(checkpoint.relative_to(WORKSPACE)),
        "checkpoint_sha256": sha256(checkpoint),
        "dataset": str(dataset.relative_to(WORKSPACE)),
        "dataset_sha256": sha256(dataset),
        "protocol": metrics["protocol_id"],
        "geometry_gate_certified": metrics["appendix_j_certified"],
        "layers": best,
    }
    return best, provenance


def plot_case(name: str, system: str, seed: int, output: Path, batch_size: int,
              selected: tuple[list[dict], dict] | None = None) -> dict:
    cases, provenance = selected if selected is not None else select_cases(name, system, seed, batch_size)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(11.2, 9.4), facecolor="white")
        grid = GridSpec(4, 2, figure=fig, height_ratios=[3, 1, 3, 1],
                        hspace=0.62, wspace=0.26, left=0.095, right=0.98,
                        bottom=0.13, top=0.83)
        for index, case in enumerate(cases):
            row, col = divmod(index, 2)
            main = fig.add_subplot(grid[2 * row, col])
            diff = fig.add_subplot(grid[2 * row + 1, col], sharex=main)
            shift = case["modulation"]
            observed = case["base_gate"]
            center = observed + shift / 2
            half_width = max(8 * abs(shift), 0.12)
            z = torch.linspace(center - half_width, center + half_width, 701)
            scale = 1.0 if case["value"] is None else case["value"]
            baseline = (activation(name, z) * scale).numpy()
            adapted = (activation(name, z + shift) * scale).numpy()
            main.plot(z, adapted, color=COLORS["ganar"], lw=2.5, label="GA-NAR", zorder=2)
            main.plot(z, baseline, color=COLORS["original"], lw=1.9,
                      ls="--", label="Original", zorder=3)
            main.scatter([observed], [float(activation(name, torch.tensor(observed)) * scale)],
                         color=COLORS["original"], edgecolor="white", lw=0.5, s=35, zorder=5)
            main.scatter([observed], [float(activation(name, torch.tensor(observed + shift)) * scale)],
                         color=COLORS["ganar"], edgecolor="white", lw=0.5, s=35, zorder=5)
            main.set_title(
                f"Layer {case['layer']}  |  sample {case['sample_index']}  |  neuron {case['neuron']}\n"
                f"shift {shift:+.4g}  |  observed |change| {case['observed_absolute_change']:.4g}",
                loc="left", fontsize=10, pad=9,
            )
            main.set_ylabel("Gated output" if name == "swiglu" else "Activation")
            main.grid(axis="y", color="#E6E6E6", lw=0.6)
            main.tick_params(axis="x", labelbottom=False)
            diff.axhline(0, color="#888888", lw=0.8)
            diff.plot(z, adapted - baseline, color=COLORS["difference"], lw=1.8)
            diff.set_ylabel("Difference", fontsize=8)
            if row == 1:
                diff.set_xlabel("Base preactivation z (local zoom)")
            diff.tick_params(axis="both", labelsize=8)
            diff.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        fig.suptitle(f"{name.upper()}: strongest observed layerwise changes", x=0.095,
                     y=0.965, ha="left", fontsize=16, fontweight="bold")
        fig.text(0.095, 0.905, f"{system}  |  seed {seed}  |  {provenance['validation_samples_scanned']}"
                 " validation samples  |  one extreme per layer",
                 fontsize=10, color="#555555")
        handles, labels = main.get_legend_handles_labels()
        fig.legend(handles[::-1], labels[::-1], loc="upper right",
                   bbox_to_anchor=(0.98, 0.935), ncol=2, frameon=False)
        footnote = ("Selected validation extrema; local frozen-modulation slices, not typical effects. "
                    "Geometry gate uncertified.")
        if name == "swiglu":
            footnote += " SwiGLU value branch fixed."
        fig.text(0.095, 0.055, footnote, fontsize=9, color="#555555")
        output.mkdir(parents=True, exist_ok=True)
        stem = output / f"{name}_strong_case"
        for extension in ("png", "pdf", "svg"):
            fig.savefig(stem.with_suffix(f".{extension}"), dpi=300, facecolor="white")
        plt.close(fig)
    (output / f"{name}_strong_case.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2),
                        help="Use one seed; by default select the strongest complete four-layer seed")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    for name, system in SETTINGS.items():
        if args.seed is None:
            candidates = {seed: select_cases(name, system, seed, args.batch_size)
                          for seed in (0, 1, 2)}
            minima = {seed: min(layer["observed_absolute_change"] for layer in cases)
                      for seed, (cases, _) in candidates.items()}
            seed = max(minima, key=minima.get)
            selected = candidates[seed]
            selected[1]["seed_selection_rule"] = (
                "Among seeds 0, 1, 2, maximize the minimum across four layers of each layer's"
                " maximum observed absolute activation-output change"
            )
            selected[1]["candidate_seed_minimum_of_layer_maxima"] = minima
        else:
            seed = args.seed
            selected = None
        provenance = plot_case(name, system, seed, args.output, args.batch_size, selected)
        scores = [round(layer["observed_absolute_change"], 5) for layer in provenance["layers"]]
        print(f"{name}: {system}, seed {seed}, strongest observed changes {scores}", flush=True)


if __name__ == "__main__":
    main()
