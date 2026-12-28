"""Summarize local-physics supervision controls with paired seed statistics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


VARIANTS = ("physical_local", "prediction_only", "shuffled_local", "uniform_local")


def _mean_sd(rows, key):
    values = np.asarray([r["mechanism"][key] if key in r.get("mechanism", {})
                         else r[key] for r in rows], dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def main():
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--root", default="ganar_lw_local_controlled")
    args = parser.parse_args()
    root = Path(args.root)
    rows = json.loads((root / "all_runs.json").read_text())
    systems = sorted({r["system"] for r in rows})
    summary = {"protocol": "ganar-lw-local-controlled-v1", "systems": {}}
    lines = [
        "# Controlled Local-Physics Guidance Ablation",
        "",
        "**INVALIDATED FOR REBUTTAL.** This archived protocol bypasses layer-wise modulation in anchor-only mode and its original heat residual evaluator was incorrect. Retained for audit only.",
        "",
        "All arms use the same global projector, layer-wise GANR, anchor, seed, data split, and 400-epoch budget. Only local rho/pi target supervision is changed. Local descriptors are trained on a fixed 75% geometry-center split and evaluated on the remaining 25% held-out centers.",
        "",
        "| System | Activation | Variant | Test MSE | Physical residual RMS | rho RMSE | pi RMSE | pi Hellinger | local gain SD |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for system in systems:
        summary["systems"][system] = {}
        activations = sorted({r["activation_label"] for r in rows if r["system"] == system})
        for activation in activations:
            summary["systems"][system][activation] = {}
            for variant in VARIANTS:
                members = [r for r in rows if r["system"] == system and
                           r["activation_label"] == activation and
                           r["local_variant"] == variant]
                if len(members) != 3:
                    raise ValueError(f"expected 3 seeds for {system}/{activation}/{variant}")
                entry = {"n": 3, "seed": [r["seed"] for r in members]}
                for key in ("mse_std",):
                    entry[key + "_mean_sd"] = _mean_sd(members, key)
                for key in ("mean_physical_residual_rms", "rho_rmse_vs_physical",
                            "pi_rmse_vs_physical", "pi_hellinger_vs_physical",
                            "local_gain_std"):
                    entry[key + "_mean_sd"] = _mean_sd(members, key)
                entry["target_loss"] = members[0]["local_target_loss"]
                entry["target_shuffle_sha256"] = members[0]["target_shuffle_sha256"]
                summary["systems"][system][activation][variant] = entry
                m = entry["mse_std_mean_sd"][0]
                res = entry["mean_physical_residual_rms_mean_sd"][0]
                rho = entry["rho_rmse_vs_physical_mean_sd"][0]
                pi = entry["pi_rmse_vs_physical_mean_sd"][0]
                hell = entry["pi_hellinger_vs_physical_mean_sd"][0]
                gain = entry["local_gain_std_mean_sd"][0]
                lines.append(f"| {system} | {activation} | {variant} | {m:.6g} | {res:.6g} | {rho:.6g} | {pi:.6g} | {hell:.6g} | {gain:.6g} |")
            full = summary["systems"][system][activation]["physical_local"]
            for variant in VARIANTS[1:]:
                control = summary["systems"][system][activation][variant]
                full_mse = full["mse_std_mean_sd"][0]
                control_mse = control["mse_std_mean_sd"][0]
                full_res = full["mean_physical_residual_rms_mean_sd"][0]
                control_res = control["mean_physical_residual_rms_mean_sd"][0]
                summary["systems"][system][activation].setdefault("paired_delta", {})[variant] = {
                    "mse_physical_minus_control": full_mse - control_mse,
                    "residual_physical_minus_control": full_res - control_res,
                }
    (root / "local_controlled_summary.json").write_text(json.dumps(summary, indent=2))
    active = []
    inactive = []
    for system, by_activation in summary["systems"].items():
        for activation, by_variant in by_activation.items():
            for variant in VARIANTS:
                sd = by_variant[variant]["local_gain_std_mean_sd"][0]
                (active if sd > 1e-3 else inactive).append(
                    f"{system}/{activation}/{variant} (local_gain_SD={sd:.4g})")
    lines += [
        "",
        "## Mechanism gate",
        "",
        "A cell is mechanism-active when the test-set local gain SD is > 1e-3. MSE-only early stopping can retain the warm anchor; inactive cells are reported but are not used as evidence that local descriptors control modulation.",
        "",
        f"Active cells: {len(active)}/84.",
        "",
        "Inactive cells:",
        "",
        *[f"- {item}" for item in inactive],
        "",
        "The positive causal pattern is evaluated only within active cells: physical_local must recover the untouched physical rho/pi targets, while prediction_only, shuffled_local, and uniform_local provide matched negative controls. Prediction MSE and physical residual are secondary outcomes and are reported even when they do not improve.",
    ]
    (root / "LOCAL_PHYSICS_CONTROLLED_ABLATION.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
