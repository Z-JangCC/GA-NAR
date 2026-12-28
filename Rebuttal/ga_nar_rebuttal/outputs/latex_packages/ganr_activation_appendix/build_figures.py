"""Reformat the frozen V23 population diagnostics for the manuscript appendix."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch

from rebuttal.plot_all_position_population import equal_count_rms
from rebuttal.plot_layer_activation_modulation import ROOT, RUNS
from rebuttal.plot_population_nonlinearity import (
    load_case, population_data, standardized_validation,
)


PACKAGE = Path(__file__).resolve().parent
FIGURES = PACKAGE / "figures"
PROVENANCE = PACKAGE / "provenance"
TIMES_FONT_DIR = Path("/usr/share/fonts/truetype/msttcorefonts")
TIMES_FONT_FILES = (
    "Times_New_Roman.ttf",
    "Times_New_Roman_Bold.ttf",
    "Times_New_Roman_Italic.ttf",
    "Times_New_Roman_Bold_Italic.ttf",
)


def register_times_new_roman() -> None:
    for filename in TIMES_FONT_FILES:
        path = TIMES_FONT_DIR / filename
        if not path.is_file():
            raise RuntimeError(f"Times New Roman font file is missing: {path}")
        font_manager.fontManager.addfont(str(path))
    regular = font_manager.FontProperties(family="Times New Roman")
    if TIMES_FONT_DIR not in Path(font_manager.findfont(
        regular, fallback_to_default=False,
    )).parents:
        raise RuntimeError("Matplotlib did not select Times New Roman")


def build_one(name: str) -> dict:
    source = json.loads((PROVENANCE / f"{name}_all_positions_analysis.json").read_text())
    arrays, _, model, current = load_case(name, source["system"], source["seed"])
    if current["checkpoint_sha256"] != source["checkpoint_sha256"]:
        raise ValueError(f"checkpoint differs from frozen figure: {name}")
    if current["dataset_sha256"] != source["dataset_sha256"]:
        raise ValueError(f"dataset differs from frozen figure: {name}")
    archive = RUNS / source["system"] / name / "physics_true" / str(source["seed"])
    metrics = json.loads((archive / "metrics.json").read_text())
    with np.load(archive / "predictions_test.npz", allow_pickle=False) as saved:
        test_ids = arrays["test"].astype(int)
        if not np.array_equal(test_ids, saved["test_index"]):
            raise ValueError(f"archived test indices differ: {name}")
        archived_prediction = saved["prediction_std"]
    x_test = ((arrays["q"][test_ids] - arrays["q_mean"]) /
              arrays["q_scale"]).astype(np.float32)
    with torch.no_grad():
        current_prediction = np.concatenate([
            model(torch.from_numpy(x_test[start:start + 128])).numpy()
            for start in range(0, len(x_test), 128)
        ], axis=0)
    replay_error = float(np.max(np.abs(current_prediction - archived_prediction)))
    if replay_error > 1e-4:
        raise ValueError(f"archived predictions do not replay: {name}, max {replay_error}")
    _, x = standardized_validation(arrays)
    distributions, summaries = population_data(name, model, x, batch_size=128)
    first_gradients = metrics["first_gradient_norms"]
    if any(first_gradients[key] <= 0 for key in ("rho", "pi", "beta")):
        raise ValueError(f"inactive controller gradient recorded: {name}")
    for observed, expected, dist in zip(
        summaries, source["layers"], distributions, strict=True,
    ):
        if observed["evaluated_neuron_positions"] != expected["positions_in_distribution"]:
            raise ValueError(f"position count differs: {name}")
        if not np.isclose(observed["p95_absolute_change"], expected["p95_absolute_change"]):
            raise ValueError(f"P95 differs: {name}")
        rms = float(np.sqrt(np.mean(dist["change"].astype(np.float64) ** 2)))
        if not np.isclose(rms, expected["rms_activation_change"]):
            raise ValueError(f"RMS differs: {name}")

    with plt.rc_context({"font.family": "Times New Roman", "font.size": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.9))
        fig.subplots_adjust(left=0.12, right=0.88, top=0.96, bottom=0.14,
                            hspace=0.28, wspace=0.24)
        density = None
        bin_checks = []
        for ax, dist, summary in zip(axes.flat, distributions, summaries, strict=True):
            gate, change = dist["gate"], dist["change"]
            y_scale = max(summary["p95_absolute_change"] / 5, 1e-7)
            transformed_gate = np.arcsinh(gate)
            transformed_change = np.arcsinh(change / y_scale)
            density = ax.hexbin(transformed_gate, transformed_change,
                                gridsize=48, mincnt=1, cmap="Blues",
                                norm=LogNorm(vmin=1, vmax=4000))
            centers, rms, bin_count = equal_count_rms(gate, change)
            full_rms = float(np.sqrt(np.mean(change.astype(np.float64) ** 2)))
            recovered_rms = float(np.sqrt(np.average(rms ** 2, weights=bin_count)))
            if bin_count.sum() != len(change) or not np.isclose(
                recovered_rms, full_rms, rtol=1e-9, atol=1e-10,
            ):
                raise ValueError(f"binned RMS does not recover full-layer RMS: {name}")
            bin_checks.append({
                "layer": summary["layer"],
                "bin_count": int(len(bin_count)),
                "smallest_bin_positions": int(bin_count.min()),
                "largest_bin_positions": int(bin_count.max()),
                "rms_reconstruction_absolute_error": abs(recovered_rms - full_rms),
            })
            ax.plot(np.arcsinh(centers), np.arcsinh(rms / y_scale),
                    color="#922D2C", linewidth=3.2, zorder=3)
            ax.set_xlim(float(transformed_gate.min()), float(transformed_gate.max()))
            ax.set_ylim(float(min(transformed_change.min(), 0)),
                        float(max(transformed_change.max(), 0)))
            ax.xaxis.set_major_formatter(FuncFormatter(
                lambda value, _: f"{np.sinh(value):.2g}"))
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda value, _, scale=y_scale: f"{scale * np.sinh(value):.2g}"))
            ax.tick_params(labelsize=11)
            ax.set_title(f"Layer {summary['layer']}", fontsize=15,
                         fontweight="bold", pad=6)
        fig.supxlabel("Gate preactivation u", y=0.075, fontsize=15)
        fig.supylabel("Signed activation change / RMS magnitude", x=0.015, fontsize=14)
        colorbar_axis = fig.add_axes([0.91, 0.16, 0.018, 0.76])
        colorbar = fig.colorbar(density, cax=colorbar_axis)
        colorbar.set_label("Positions / bin", fontsize=13)
        colorbar.ax.tick_params(labelsize=11)
        fig.legend(handles=[
            Patch(facecolor="#0F4D92", label="Gate positions"),
            Line2D([0], [0], color="#922D2C", lw=3.2, label="Binned RMS change"),
        ], loc="lower center", bbox_to_anchor=(0.49, 0.018),
                   ncol=2, frameon=False, fontsize=12)
        FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES / f"{name}_appendix.pdf", dpi=300, facecolor="white")
        plt.close(fig)
    current_code_hash = hashlib.sha256((ROOT / "rebuttal/model.py").read_bytes()).hexdigest()
    return {
        "activation": name,
        "system": source["system"],
        "seed": source["seed"],
        "archived_model_code_sha256": metrics["source_hashes"]["model_code"],
        "current_model_code_sha256": current_code_hash,
        "model_code_hashes_match": current_code_hash == metrics["source_hashes"]["model_code"],
        "archived_test_prediction_max_abs_error": replay_error,
        "acceptance_tolerance": 1e-4,
        "controller_first_gradient_norms": first_gradients,
        "binned_rms_checks": bin_checks,
        "test_count": int(len(test_ids)),
        "checkpoint_sha256": source["checkpoint_sha256"],
        "dataset_sha256": source["dataset_sha256"],
    }


def main() -> None:
    register_times_new_roman()
    torch.set_num_threads(1)
    audit = []
    for name in ("relu", "gelu", "softplus", "swiglu"):
        row = build_one(name)
        audit.append(row)
        print(f"built {name}_appendix.pdf; archived prediction max error "
              f"{row['archived_test_prediction_max_abs_error']:.3g}", flush=True)
    (PROVENANCE / "replay_audit.json").write_text(json.dumps({
        "status": "CURRENT_CODE_BEHAVIORAL_REPLAY_ONLY",
        "scope": "Selected V23 physics_true seed-2 checkpoints and archived test predictions",
        "source_code_identity_claimed": False,
        "cases": audit,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
