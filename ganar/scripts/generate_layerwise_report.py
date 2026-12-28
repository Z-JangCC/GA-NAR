from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..models import (GANRPreBackbone, GANRUniformDepth,
                      GeometryAdaptiveNonlinearRepresentation)
from ..models.baselines import (ParameterMatchedReLU, ParameterMatchedSwiGLU,
                                matched_width)


ROOT = Path("outputs")
SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")


def _rows():
    path = ROOT / "all_runs.json"
    if not path.exists():
        raise FileNotFoundError("outputs/all_runs.json is missing; run run_formal first")
    return json.loads(path.read_text())


def _group(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["system"], row["model"])].append(row)
    return grouped


def _mean(rows, key):
    vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    return float(np.mean(vals)) if vals else None


def _layer_mean(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), list)]
    if not vals:
        return None
    return np.mean(np.asarray(vals, dtype=float), axis=0).tolist()


def _parameter_counts(system, model):
    # Formal systems have fixed input/output dimensions; these values are
    # read from the selected checkpoint-independent dataset metadata.
    from ..data import load_dataset
    b = load_dataset(system)
    d, m = b.x.shape[1], b.y.shape[1]
    classes = {
        "ganar": GeometryAdaptiveNonlinearRepresentation,
        "ganar_uniformdepth": GANRUniformDepth,
        "ganar_prebackbone": GANRPreBackbone,
    }
    if model in classes:
        meta = json.loads((Path("data_store/geometry") / system / "geometry.json").read_text())
        obj = classes[model](d, m, np.asarray(meta["projector"]))
    elif model == "pm_swiglu":
        obj = ParameterMatchedSwiGLU(d, m, matched_width(d, m, "swiglu"))
    elif model == "pm_relu":
        obj = ParameterMatchedReLU(d, m, matched_width(d, m, "relu"))
    else:
        return None
    total = sum(p.numel() for p in obj.parameters())
    trainable = sum(p.numel() for p in obj.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def build_summary(rows):
    grouped = _group(rows)
    summary = {
        "protocol": "ganar-layerwise-v1",
        "parent_protocol": "ganar-optimized-final-v1",
        "candidate": "O03",
        "neural_run_budget": 42,
        "runs_completed": len(rows),
        "status_counts": {s: sum(r.get("status") == s for r in rows)
                           for s in sorted({r.get("status") for r in rows})},
        "systems": {},
        "parameter_counts": {},
    }
    model_names = sorted({r["model"] for r in rows})
    for system in SYSTEMS:
        system_models = {}
        for model in model_names:
            rs = grouped.get((system, model), [])
            if not rs:
                continue
            system_models[model] = {
                "n": len(rs),
                "mse_std_mean": _mean(rs, "mse_std"),
                "mse_std_sd": float(np.std([r["mse_std"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                "mean_physical_residual": _mean(rs, "mean_physical_residual"),
                "D_sub_pen_mean": _mean(rs, "D_sub_pen"),
                "D_int_mean": _mean(rs, "D_int"),
                "E_int_mean": _mean(rs, "E_int"),
                "E_alloc_mean": _mean(rs, "E_alloc"),
                "D_beta_unif_mean": _mean(rs, "D_beta_unif"),
                "V_beta_state_mean": _mean(rs, "V_beta_state"),
                "R_pre_mean": _layer_mean(rs, "R_pre"),
                "R_act_mean": _layer_mean(rs, "R_act"),
                "seeds": [{"seed": r["seed"], "mse_std": r.get("mse_std"),
                           "D_beta_unif": r.get("D_beta_unif"),
                           "V_beta_state": r.get("V_beta_state"),
                           "R_pre": r.get("R_pre"), "R_act": r.get("R_act")}
                          for r in sorted(rs, key=lambda x: x["seed"])],
            }
            summary["parameter_counts"].setdefault(system, {})[model] = _parameter_counts(system, model)
        summary["systems"][system] = system_models

    p1 = summary["systems"]["ieee118_acpf"]
    if "ganar" in p1 and "pm_swiglu" in p1:
        ga = {r["seed"]: r["mse_std"] for r in grouped[("ieee118_acpf", "ganar")]}
        pm = {r["seed"]: r["mse_std"] for r in grouped[("ieee118_acpf", "pm_swiglu")]}
        summary["p1_primary_endpoint"] = {
            "seed_deltas_ga_minus_pm": {str(s): ga[s] - pm[s] for s in sorted(ga)},
            "all_three_ga_lower": all(ga[s] < pm[s] for s in ga),
        }
    contrasts = {}
    for control in ("ganar_uniformdepth", "ganar_prebackbone", "ganar_randproj"):
        if ("ieee118_acpf", control) in grouped:
            ga = {r["seed"]: r["mse_std"] for r in grouped[("ieee118_acpf", "ganar")]}
            co = {r["seed"]: r["mse_std"] for r in grouped[("ieee118_acpf", control)]}
            contrasts[control] = {str(s): ga[s] - co[s] for s in sorted(ga)}
    summary["p1_control_mse_deltas_ga_minus_control"] = contrasts
    intervention_path = ROOT / "layerwise_interventions.json"
    if intervention_path.exists():
        summary["post_training_interventions"] = json.loads(intervention_path.read_text())
    return summary


def render(summary):
    lines = [
        "# Layer-wise GA-NAR Final Report", "",
        "Protocol: `ganar-layerwise-v1`, parent configuration: `ganar-optimized-final-v1` (locked candidate O03).", "",
        f"The formal matrix contains {summary['runs_completed']} completed neural runs (budget {summary['neural_run_budget']}).",
        "All non-layer-wise settings use the locked GA-NAR configuration: 128 hidden units, branch width 8, four blocks, SwiGLU width 256, AdamW, cosine LR, 400 epochs, patience 50, 50-epoch warm-up, final geometry-loss weights 0.5/0.5, and branch output scale 0.1.", "",
        "## P1 primary endpoint", "",
    ]
    primary = summary.get("p1_primary_endpoint", {})
    lines.append(f"GA-NAR lower than PM-SwiGLU for all three seeds: **{primary.get('all_three_ga_lower')}**.")
    for seed, delta in primary.get("seed_deltas_ga_minus_pm", {}).items():
        lines.append(f"- seed {seed}: GA-NAR − PM-SwiGLU standardized MSE = `{delta:.8g}`")
    lines += ["", "## Mean standardized MSE by system/model", "", "| System | Model | n | MSE mean ± SD | D_sub_pen | D_int | E_int | E_alloc |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for system, models in summary["systems"].items():
        for model, d in models.items():
            fmt = lambda x: "N/A" if x is None else f"{x:.6g}"
            lines.append(f"| {system} | {model} | {d['n']} | {fmt(d['mse_std_mean'])} ± {fmt(d['mse_std_sd'])} | {fmt(d['D_sub_pen_mean'])} | {fmt(d['D_int_mean'])} | {fmt(d['E_int_mean'])} | {fmt(d['E_alloc_mean'])} |")
    lines += ["", "## Layer-wise diagnostics", "", "`D_beta_unif` is mean absolute deviation from fixed uniform depth allocation; `V_beta_state` is the mean across-state variance of beta. `R_pre` and `R_act` are per-layer realized gate preactivation and SiLU activation changes. These are empirical surrogate diagnostics, not physical layer capacities.", ""]
    for system, models in summary["systems"].items():
        for model in ("ganar", "ganar_uniformdepth", "ganar_prebackbone"):
            if model in models:
                d = models[model]
                lines.append(f"- `{system}/{model}`: D_beta_unif={d['D_beta_unif_mean']}, V_beta_state={d['V_beta_state_mean']}, R_pre={d['R_pre_mean']}, R_act={d['R_act_mean']}")
    lines += ["", "## P1 control contrasts (GA-NAR − control MSE)", ""]
    for control, deltas in summary["p1_control_mse_deltas_ga_minus_control"].items():
        lines.append(f"- `{control}`: " + ", ".join(f"seed {s} `{v:.8g}`" for s, v in deltas.items()))
    lines += ["", "## Parameter audit", "", "UniformDepth retains the beta-head interface in the state dict but freezes it, so it has the same total parameter count and 132 fewer trainable parameters than full Layer-wise GA-NAR. PreBackbone omits beta and is also exactly 132 trainable parameters smaller, as specified.", "", "## Claim boundary", "", "These results are empirical outcomes of the registered finite-scale geometry and selected checkpoints. They do not establish universal optimality, intrinsic coordinate-free geometry, true physical layer capacity, or statistical significance.", ""]
    if "post_training_interventions" in summary:
        lines += ["## Post-training depth interventions", "", "No additional training runs were used. Predictions were recomputed from selected GA-NAR checkpoints with learned, fixed-uniform, and sample-shuffled beta.", "", "| System | Learned MSE | Uniform beta MSE | Shuffled beta MSE |", "|---|---:|---:|---:|"]
        for system, vals in summary["post_training_interventions"].items():
            lines.append(f"| {system} | {vals['learned']['mse_std']:.6g} | {vals['uniform']['mse_std']:.6g} | {vals['sample_shuffled']['mse_std']:.6g} |")
        lines.append("")
    return "\n".join(lines)


def main():
    summary = build_summary(_rows())
    Path("outputs/layerwise_final_summary.json").write_text(json.dumps(summary, indent=2))
    Path("LAYERWISE_FINAL_REPORT.md").write_text(render(summary))
    print(json.dumps({"runs_completed": summary["runs_completed"],
                      "p1_primary_endpoint": summary.get("p1_primary_endpoint")}, indent=2))


if __name__ == "__main__":
    main()
