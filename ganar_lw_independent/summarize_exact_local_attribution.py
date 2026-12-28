"""Aggregate fixed-epoch exact-local controls and frozen interventions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


VARIANTS = ("physical", "prediction_only", "shuffled", "uniform", "physical_mean")


def stats(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "by_seed": values.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("ganar_lw_exact_local_attribution"))
    args = parser.parse_args()
    rows = [json.loads(path.read_text()) for path in sorted(args.root.glob("ieee118_acpf/relu/*/*/metrics.json"))]
    if len(rows) != 15:
        raise ValueError(f"expected 15 completed runs, found {len(rows)}")
    rows.sort(key=lambda row: (row["variant"], row["seed"]))
    for variant in VARIANTS:
        members = [row for row in rows if row["variant"] == variant]
        if [row["seed"] for row in members] != [0, 1, 2]:
            raise ValueError(f"incomplete seed triplet: {variant}")
        if any(row["epochs"] != 200 for row in members):
            raise ValueError(f"non-200-epoch checkpoint: {variant}")
    (args.root / "all_runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    interventions = json.loads((args.root / "frozen_interventions.json").read_text())
    intervention_lookup = {(row["variant"], row["seed"]): row for row in interventions}
    if len(intervention_lookup) != 15:
        raise ValueError("frozen intervention audit is incomplete")
    summary = {"protocol": "exact-local-layerwise-attribution-v1", "variants": {},
               "comparison": {}}
    lines = ["# Exact-Trace Local Physics Attribution", "",
             "IEEE-118/ReLU; same rank-4 global projector and frozen activation-matched anchor in every arm. The local controller directly modulates all four anchor activation gates. Each arm runs 200 fixed epochs with seeds 0, 1, 2. Local targets use 768 training centers; 256 centers are held out. Shuffling is confined to the training centers.",
             "", "| Target arm | Test MSE | AC residual RMS | Held-out rho RMSE | Held-out pi RMSE | Layer 1 gate modulation |",
             "|---|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        members = [row for row in rows if row["variant"] == variant]
        item = {}
        for key in ("test_mse", "test_residual_natural", "rho_rmse_heldout",
                    "pi_rmse_heldout"):
            item[key] = stats([row[key] for row in members])
        item["layer_gate_ratio"] = [stats([row["modulation_gate_rms_ratio"][i]
                                            for row in members]) for i in range(4)]
        summary["variants"][variant] = item
        lines.append(f"| {variant} | {item['test_mse']['mean']:.8g} | "
                     f"{item['test_residual_natural']['mean']:.8g} | "
                     f"{item['rho_rmse_heldout']['mean']:.6g} | "
                     f"{item['pi_rmse_heldout']['mean']:.6g} | "
                     f"{item['layer_gate_ratio'][0]['mean']:.4g} |")
    physical = [row for row in rows if row["variant"] == "physical"]
    lines += ["", "## Paired Comparisons", "",
              "Negative delta means the physical-target model is better. Every comparison uses the same three seed-matched anchors.", "",
              "| Control | Test MSE delta (physical - control) | AC residual delta | Seed wins, MSE / residual |",
              "|---|---:|---:|---:|"]
    for variant in VARIANTS[1:]:
        control = [row for row in rows if row["variant"] == variant]
        dm = np.asarray([a["test_mse"]-b["test_mse"] for a,b in zip(physical,control)])
        dr = np.asarray([a["test_residual_natural"]-b["test_residual_natural"]
                         for a,b in zip(physical,control)])
        summary["comparison"][variant] = {"mse_delta": stats(dm),
                                           "residual_delta": stats(dr),
                                           "mse_wins": int(np.sum(dm<0)),
                                           "residual_wins": int(np.sum(dr<0))}
        lines.append(f"| {variant} | {dm.mean():+.8g} | {dr.mean():+.8g} | "
                     f"{int(np.sum(dm<0))}/3 / {int(np.sum(dr<0))}/3 |")
    lines += ["", "## Frozen-Weight Local Interventions", "",
              "The following interventions use the trained physical-target checkpoint without retraining. The rho and pi sample permutations preserve each descriptor's marginal distribution and never interchange the pi channels.", "",
              "| Intervention | Test MSE (mean) | AC residual RMS (mean) | Prediction RMS change |",
              "|---|---:|---:|---:|"]
    for name in ("natural", "rho_shuffled", "pi_shuffled", "rho_pi_shuffled",
                 "physical_mean", "uniform"):
        values = [intervention_lookup[("physical", seed)]["interventions"][name]
                  for seed in (0, 1, 2)]
        aggregate = {key: stats([row[key] for row in values])
                     for key in ("mse", "residual_rms", "prediction_change_rms")}
        summary.setdefault("physical_frozen_interventions", {})[name] = aggregate
        lines.append(f"| {name} | {aggregate['mse']['mean']:.8g} | "
                     f"{aggregate['residual_rms']['mean']:.8g} | "
                     f"{aggregate['prediction_change_rms']['mean']:.8g} |")
    lines += ["", "## Interpretation", "",
              "The physical targets are learned on held-out geometry centers and the active modulation path changes predictions when local descriptors are permuted. This supports a local physical guidance mechanism relative to prediction-only and shuffled supervision. However, the physical-mean target arm is statistically indistinguishable at this three-seed scale and the pi=0.5 uniform arm is slightly better in all three seeds. Therefore this experiment does not establish an incremental predictive benefit from pointwise physical variation over a constant controller. The revised exact-trace protocol is distinct from the submitted stochastic-target implementation.",
              "", "## Additional Validation Pilots", "",
              "Validation-only, 40-epoch pilots were run on Kuramoto/ReLU and IEEE/GELU/SwiGLU before any full-budget extension. Kuramoto physical-target descriptor recovery was worse than the training-mean constant and its validation MSE was worse than prediction-only. IEEE/GELU and IEEE/SwiGLU recovered the exact descriptors but did not beat prediction-only validation MSE. They are negative scope checks, not hidden test-set exclusions or part of this 15-run table."]
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.root / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
