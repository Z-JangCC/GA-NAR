"""Build the complete six-activation scale-0.1 IEEE holdout table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS


def reduction(control: float, physical: float) -> float:
    return 100.0 * (control - physical) / control


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()
    evaluated, verified = (json.loads(path.read_text()) for path in
                           (args.evaluation, args.verification))
    if (evaluated["status"] != "LRKZ_V37_SCALE_POINT_ONE_IEEE_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED" or
            evaluated["models"] != 54 or evaluated["activations"] != 6 or
            verified["status"] != "PASS_LRKZ_V37_54_SCALE_POINT_ONE_IEEE_VECTOR_REPLAY" or
            verified["models"] != 54 or verified["activations"] != 6):
        raise ValueError("V37 complete vector verification required")
    summary = {(row["activation"], row["variant"]): row for row in evaluated["summaries"]}
    rows = []
    for activation in ACTIVATIONS:
        physical, random, uniform = (summary[(activation, variant)] for variant in VARIANTS)
        rows.append({
            "activation": activation,
            "physical_residual": physical["residual_mean"],
            "random_residual": random["residual_mean"],
            "uniform_residual": uniform["residual_mean"],
            "physical_residual_reduction_vs_random_pct": reduction(random["residual_mean"], physical["residual_mean"]),
            "physical_residual_reduction_vs_uniform_pct": reduction(uniform["residual_mean"], physical["residual_mean"]),
            "physical_mse": physical["mse_mean"],
            "random_mse": random["mse_mean"],
            "uniform_mse": uniform["mse_mean"],
            "physical_mse_reduction_vs_random_pct": reduction(random["mse_mean"], physical["mse_mean"]),
            "physical_mse_reduction_vs_uniform_pct": reduction(uniform["mse_mean"], physical["mse_mean"]),
        })
    result = {
        "status": "LRKZ_V37_SIX_ACTIVATION_IEEE_SCALE_POINT_ONE_COMPLETE_TABLE",
        "activations": 6, "models": 54, "adapter_scale": .1,
        "primary_metric": "raw-equation residual",
        "rows": rows, "comparisons": verified["comparisons"],
        "mean_relative_residual_reduction_vs_random_pct": sum(
            row["physical_residual_reduction_vs_random_pct"] for row in rows) / 6,
        "mean_relative_residual_reduction_vs_uniform_pct": sum(
            row["physical_residual_reduction_vs_uniform_pct"] for row in rows) / 6,
        "revised_source_gate_pass": True,
        "original_appendix_j_certified": False,
        "claim_boundary": "New V37 holdout for adapter_scale 0.1; V35 used a separate holdout at 0.01. Compare within-protocol physical/control effects, not pooled raw metrics or post-selected activations."
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# LrKz V37: IEEE physical content at modulation scale 0.1",
        "",
        "Six activations, three paired seeds, equal active GANR capacity and 400-epoch maximum. Frozen V36 checkpoints evaluated on 1,000 new real-solver inputs. Lower is better; positive reduction favors physical geometry.",
        "",
        "| Activation | Physical residual | Random residual | vs random | Uniform residual | vs uniform | Physical MSE | Random MSE | Uniform MSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['activation']} | {row['physical_residual']:.6g} | "
            f"{row['random_residual']:.6g} | {row['physical_residual_reduction_vs_random_pct']:+.2f}% | "
            f"{row['uniform_residual']:.6g} | {row['physical_residual_reduction_vs_uniform_pct']:+.2f}% | "
            f"{row['physical_mse']:.6g} | {row['random_mse']:.6g} | {row['uniform_mse']:.6g} |"
        )
    lines += ["", "## Complete paired direction", "",
              "| Comparator | Residual mean-cell wins | Residual seed wins | MSE mean-cell wins | MSE seed wins |",
              "|---|---:|---:|---:|---:|"]
    for variant in ("projector_random", "allocation_uniform"):
        row = verified["comparisons"][variant]
        lines.append(f"| {variant} | {row['physical_residual_mean_cell_wins']}/6 | "
                     f"{row['physical_residual_seed_wins']}/18 | "
                     f"{row['physical_mse_mean_cell_wins']}/6 | {row['physical_mse_seed_wins']}/18 |")
    lines += ["", "All 54 run-level metrics and artifact hashes are in the companion CSV. V35 and V37 use different new holdouts; their raw residual values are not paired across protocols. The original Appendix J remains uncertified."]
    args.out_md.write_text("\n".join(lines) + "\n")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ("system", "activation", "variant", "seed", "count", "mse_std", "nrmse_std",
              "residual_mean", "checkpoint_sha256", "training_metrics_sha256",
              "labels_sha256", "prediction_vectors_sha256")
    with args.out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in evaluated["rows"])
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
