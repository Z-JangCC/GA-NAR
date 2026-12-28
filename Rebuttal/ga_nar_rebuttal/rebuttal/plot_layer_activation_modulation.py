"""Plot local activation responses from active V23 GA-NAR checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from torch.nn import functional as F

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
CONFIG = ROOT / "configs/lrkz_h7_revised_400e_v23.json"
RUNS = ROOT / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23"
OUTPUT = ROOT / "outputs/figures/activation_modulation_v23"
SETTINGS = {
    "relu": "ieee118_acpf",
    "gelu": "ieee118_acpf",
    "softplus": "nonlinear_heat_fem",
    "swiglu": "ieee118_acpf",
}
COLORS = {"original": "#4D4D4D", "ganar": "#0F4D92", "difference": "#B64342"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def activation(name: str, z: torch.Tensor) -> torch.Tensor:
    if name == "relu":
        return F.relu(z)
    if name == "gelu":
        return F.gelu(z)
    if name == "softplus":
        return F.softplus(z)
    if name == "swiglu":
        return F.silu(z)
    raise ValueError(name)


def load_case(name: str, system: str, seed: int) -> tuple[list[dict], dict]:
    config = json.loads(CONFIG.read_text())
    arrays, dataset, _, _, _, _, projector, _ = load_assets(
        WORKSPACE, ROOT, config, system, "physics_true", seed)
    sample_index = int(arrays["val"][0])
    x = ((arrays["q"][sample_index] - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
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
        len(x), arrays["z"].shape[1], projector, name, adapter_scale=config["training"]["adapter_scale"]
    ).eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    with torch.no_grad():
        _, aux = model(torch.from_numpy(x).unsqueeze(0), return_aux=True, return_diagnostics=True)
        diagnostics = model.last_diagnostics
        if diagnostics is None or len(diagnostics) != 4:
            raise ValueError("active four-layer modulation diagnostics unavailable")
        details = []
        for layer, entry in enumerate(diagnostics):
            delta = entry["modulation"][0]
            rank = torch.argsort(delta.abs())
            neuron = int(rank[round(0.75 * (len(rank) - 1))])
            base = float(entry["base_gate"][0, neuron])
            shift = float(delta[neuron])
            adapted = float(entry["modulated_gate"][0, neuron])
            if not np.isclose(base + shift, adapted, atol=1e-6):
                raise ValueError(f"layer {layer + 1} modulation does not match its gate")
            value = None
            if name == "swiglu":
                value = float(entry["value"][0, neuron])
            details.append({"layer": layer + 1, "neuron": neuron, "base_gate": base,
                            "modulation": shift, "modulated_gate": adapted, "value": value,
                            "modulation_rms": float(delta.square().mean().sqrt())})
    provenance = {"activation": name, "system": system, "seed": seed,
                  "sample_split": "validation", "sample_index": sample_index,
                  "neuron_rule": "75th percentile of absolute layer modulation, selected independently per layer",
                  "curve_definition": "f(z) versus f(z + fixed sample-conditioned modulation); SwiGLU multiplies both by the fixed value-branch neuron",
                  "scope": "Local conditional response, not a globally replaced scalar activation or a causal effect estimate",
                  "checkpoint": str(checkpoint.relative_to(WORKSPACE)),
                  "checkpoint_sha256": sha256(checkpoint),
                  "dataset": str(dataset.relative_to(WORKSPACE)),
                  "dataset_sha256": sha256(dataset),
                  "protocol": metrics["protocol_id"],
                  "geometry_gate_certified": metrics["appendix_j_certified"],
                  "rho": float(aux["rho"][0]), "pi": aux["pi"][0].tolist(),
                  "beta": aux["beta"][0].tolist(), "layers": details}
    return details, provenance


def plot_case(name: str, system: str, seed: int, output: Path) -> dict:
    details, provenance = load_case(name, system, seed)
    with plt.rc_context({"font.family": "DejaVu Sans",
                         "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none",
                         "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(11.2, 9.2), facecolor="white")
        grid = GridSpec(4, 2, figure=fig, height_ratios=[3, 1, 3, 1],
                        hspace=0.55, wspace=0.22, left=0.09, right=0.98,
                        bottom=0.12, top=0.84)
        for index, detail in enumerate(details):
            row, col = divmod(index, 2)
            main = fig.add_subplot(grid[2 * row, col])
            diff = fig.add_subplot(grid[2 * row + 1, col], sharex=main)
            shift = detail["modulation"]
            base_gate = detail["base_gate"]
            lo = min(-3.5, base_gate - 0.5)
            hi = max(3.5, base_gate + 0.5)
            z = torch.linspace(lo, hi, 701)
            scale = 1.0 if detail["value"] is None else detail["value"]
            baseline = (activation(name, z) * scale).numpy()
            adapted = (activation(name, z + shift) * scale).numpy()
            main.plot(z, adapted, color=COLORS["ganar"], lw=2.4,
                      label="GA-NAR", zorder=2)
            main.plot(z, baseline, color=COLORS["original"], lw=1.9,
                      ls="--", label="Original", zorder=3)
            main.scatter([base_gate], [float(activation(name, torch.tensor(base_gate)) * scale)],
                         color=COLORS["original"], s=22, zorder=4)
            main.scatter([base_gate], [float(activation(name, torch.tensor(base_gate + shift)) * scale)],
                         color=COLORS["ganar"], s=22, zorder=4)
            main.set_title(f"Layer {detail['layer']}  |  neuron {detail['neuron']}  |  shift {shift:+.4f}",
                           loc="left", fontsize=11, pad=8)
            main.set_ylabel("Gate output" if name == "swiglu" else "Activation")
            main.grid(axis="y", color="#E6E6E6", lw=0.6)
            main.tick_params(axis="x", labelbottom=False)
            diff.axhline(0, color="#A0A0A0", lw=0.7)
            diff.plot(z, adapted - baseline, color=COLORS["difference"], lw=1.6)
            diff.set_ylabel("Difference", fontsize=8)
            if row == 1:
                diff.set_xlabel("Base preactivation z")
            diff.tick_params(axis="both", labelsize=8)
            diff.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        fig.suptitle(f"{name.upper()}: layerwise conditional activation response", x=0.09,
                     y=0.97, ha="left", fontsize=16, fontweight="bold")
        fig.text(0.09, 0.91, f"{system}  |  seed {seed}  |  validation sample {provenance['sample_index']}"
                 "  |  fixed per-neuron modulation", fontsize=10, color="#555555")
        handles, labels = main.get_legend_handles_labels()
        fig.legend(handles[::-1], labels[::-1], loc="upper right",
                   bbox_to_anchor=(0.98, 0.94), ncol=2, frameon=False)
        if name == "swiglu":
            fig.text(0.09, 0.05, "Local response; SwiGLU gate uses a fixed value-branch neuron. Geometry gate uncertified.",
                     fontsize=9, color="#555555")
        else:
            fig.text(0.09, 0.05, "Local response for one validation sample and neuron; geometry gate uncertified.",
                     fontsize=9, color="#555555")
        output.mkdir(parents=True, exist_ok=True)
        stem = output / f"{name}_layerwise_activation"
        for extension in ("png", "pdf", "svg"):
            fig.savefig(stem.with_suffix(f".{extension}"), dpi=300, facecolor="white")
        plt.close(fig)
    (output / f"{name}_layerwise_activation.json").write_text(
        json.dumps(provenance, indent=2) + "\n")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    for activation_name, system in SETTINGS.items():
        provenance = plot_case(activation_name, system, args.seed, args.output)
        shifts = [round(layer["modulation"], 5) for layer in provenance["layers"]]
        print(f"{activation_name}: {system}, sample {provenance['sample_index']}, shifts {shifts}")


if __name__ == "__main__":
    main()
