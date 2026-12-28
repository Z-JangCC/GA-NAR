"""Summarize all 18 V33 cells without selecting on holdout outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


H7 = {
    ("ieee118_acpf", "relu"), ("ieee118_acpf", "gelu"),
    ("ieee118_acpf", "swiglu"), ("kuramoto64", "relu"),
    ("kuramoto64", "gelu"), ("nonlinear_heat_fem", "relu"),
    ("nonlinear_heat_fem", "softplus"),
}


def reduction(control: float, physical: float) -> float:
    return 100.0 * (control - physical) / control


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()
    evaluated = json.loads(args.evaluation.read_text())
    verified = json.loads(args.verification.read_text())
    if (evaluated["models"] != 162 or evaluated["settings"] != 18 or
            verified["status"] != "PASS_LRKZ_FULL18_V33_162_FROZEN_MODELS_VECTOR_REPLAY" or
            verified["models"] != 162 or verified["settings"] != 18):
        raise ValueError("V33 full-coverage evaluation is not verified")
    root = args.evaluation.resolve().parents[2]
    seed_rows = []
    for row in evaluated["rows"]:
        metrics_path = (root / "rebuttal_runs/LRKZ_FULL18_ACTIVE_TRAIN_V32" /
                        row["system"] / row["activation"] / row["variant"] /
                        str(row["seed"]) / "metrics.json")
        if sha(metrics_path) != row["v32_metrics_sha256"]:
            raise ValueError("V33 source training metrics changed")
        training = json.loads(metrics_path.read_text())
        seed_rows.append({**row, "best_epoch": training["best_epoch"],
                          "training_wall_sec": training["training_wall_sec"],
                          "trainable_parameters": training["trainable_parameters"]})
    training_summary = {}
    for variant in ("physics_true", "projector_random", "allocation_uniform"):
        part = [row for row in seed_rows if row["variant"] == variant]
        training_summary[variant] = {
            "runs": len(part),
            "selected_epoch_min": min(row["best_epoch"] for row in part),
            "selected_epoch_median": statistics.median(row["best_epoch"] for row in part),
            "selected_epoch_max": max(row["best_epoch"] for row in part),
            "training_wall_median_sec": statistics.median(row["training_wall_sec"] for row in part),
        }
    summaries = {(row["system"], row["activation"], row["variant"]): row
                 for row in evaluated["summaries"]}
    cells = []
    for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        for activation in ("relu", "gelu", "silu", "mish", "softplus", "swiglu"):
            key = (system, activation)
            physical = summaries[key + ("physics_true",)]
            random = summaries[key + ("projector_random",)]
            uniform = summaries[key + ("allocation_uniform",)]
            cells.append({
                "system": system, "activation": activation,
                "selected_in_legacy_h7": key in H7,
                "physical_mse_mean": physical["mse_mean"],
                "random_mse_mean": random["mse_mean"],
                "uniform_mse_mean": uniform["mse_mean"],
                "physical_residual_mean": physical["residual_mean"],
                "random_residual_mean": random["residual_mean"],
                "uniform_residual_mean": uniform["residual_mean"],
                "physical_residual_reduction_vs_random_pct": reduction(
                    random["residual_mean"], physical["residual_mean"]),
                "physical_residual_reduction_vs_uniform_pct": reduction(
                    uniform["residual_mean"], physical["residual_mean"]),
                "physical_mse_reduction_vs_random_pct": reduction(
                    random["mse_mean"], physical["mse_mean"]),
                "physical_mse_reduction_vs_uniform_pct": reduction(
                    uniform["mse_mean"], physical["mse_mean"]),
            })
    if len(cells) != 18 or sum(row["selected_in_legacy_h7"] for row in cells) != 7:
        raise ValueError("V33 cells or H7 selection count incomplete")
    groups = {}
    for label, part in (
        ("all_18", cells), ("legacy_h7_selected", [r for r in cells if r["selected_in_legacy_h7"]]),
        ("legacy_h7_unselected", [r for r in cells if not r["selected_in_legacy_h7"]]),
        *((system, [r for r in cells if r["system"] == system])
          for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")),
    ):
        groups[label] = {"cells": len(part)}
        selected = {(row["system"], row["activation"]) for row in part}
        for comparator in ("random", "uniform"):
            variant = "projector_random" if comparator == "random" else "allocation_uniform"
            paired_rows = [row for row in evaluated["paired"]
                           if row["comparator"] == variant and
                           (row["system"], row["activation"]) in selected]
            if len(paired_rows) != 3 * len(part):
                raise ValueError(f"V33 incomplete paired seeds: {label}/{comparator}")
            groups[label][f"seed_pairs_vs_{comparator}"] = len(paired_rows)
            groups[label][f"physical_residual_seed_wins_vs_{comparator}"] = sum(
                row["control_minus_physical_residual"] > 0 for row in paired_rows)
            groups[label][f"physical_mse_seed_wins_vs_{comparator}"] = sum(
                row["control_minus_physical_mse"] > 0 for row in paired_rows)
            for metric in ("residual", "mse"):
                key = f"physical_{metric}_reduction_vs_{comparator}_pct"
                groups[label][f"physical_{metric}_mean_cell_wins_vs_{comparator}"] = sum(
                    row[key] > 0 for row in part)
                groups[label][f"mean_cell_relative_{metric}_reduction_vs_{comparator}_pct"] = sum(
                    row[key] for row in part) / len(part)
    result = {
        "status": "LRKZ_FULL18_V33_COMPLETE_RESIDUAL_FIRST_DESCRIPTIVE_TABLE",
        "models": 162, "settings": 18, "primary_metric": "raw-equation residual",
        "secondary_metric": "standardized prediction MSE",
        "cells": cells, "groups": groups,
        "training_summary": training_summary,
        "verified_seed_pairs": verified["comparisons"],
        "claim_boundary": (
            "V32/V33 is a new all-18 active-path exploratory protocol with a fresh "
            "holdout. It is not the submitted legacy Table 3 or Appendix H protocol, "
            "and Appendix J remains uncertified. All adverse cells are retained."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")
    csv_fields = ("system", "activation", "variant", "seed", "holdout_count",
                  "mse_std", "nrmse_std", "residual_mean", "best_epoch",
                  "training_wall_sec", "trainable_parameters", "checkpoint_sha256",
                  "v32_metrics_sha256", "v33_labels_sha256", "prediction_vectors_sha256")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in csv_fields} for row in seed_rows)
    lines = [
        "# LrKz V33: complete 18-setting physical-origin comparison",
        "",
        "Frozen V32 active-GANR checkpoints on a fresh real-solver holdout. Three paired seeds per setting. Lower is better; positive reduction favors the physical arm. All 162 seed-level rows and artifact hashes are in the companion CSV.",
        "",
        "| System | Activation | H7? | Physical residual | Random residual | vs random | Uniform residual | vs uniform | Physical MSE | Random MSE | Uniform MSE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cells:
        lines.append(
            f"| {row['system']} | {row['activation']} | {'yes' if row['selected_in_legacy_h7'] else 'no'} | "
            f"{row['physical_residual_mean']:.6g} | {row['random_residual_mean']:.6g} | "
            f"{row['physical_residual_reduction_vs_random_pct']:+.2f}% | "
            f"{row['uniform_residual_mean']:.6g} | "
            f"{row['physical_residual_reduction_vs_uniform_pct']:+.2f}% | "
            f"{row['physical_mse_mean']:.6g} | {row['random_mse_mean']:.6g} | "
            f"{row['uniform_mse_mean']:.6g} |"
        )
    lines += ["", "## Coverage and direction", "",
              "| Group | Cells | Residual wins vs random | Residual wins vs uniform | MSE wins vs random | MSE wins vs uniform |",
              "|---|---:|---:|---:|---:|---:|"]
    for label in ("all_18", "legacy_h7_selected", "legacy_h7_unselected",
                  "ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        row = groups[label]
        lines.append(
            f"| {label} | {row['cells']} | "
            f"{row['physical_residual_mean_cell_wins_vs_random']}/{row['cells']} | "
            f"{row['physical_residual_mean_cell_wins_vs_uniform']}/{row['cells']} | "
            f"{row['physical_mse_mean_cell_wins_vs_random']}/{row['cells']} | "
            f"{row['physical_mse_mean_cell_wins_vs_uniform']}/{row['cells']} |"
        )
    lines += ["", "## Paired seed direction", "",
              "| Group | Seed pairs | Residual wins vs random | Residual wins vs uniform | MSE wins vs random | MSE wins vs uniform |",
              "|---|---:|---:|---:|---:|---:|"]
    for label in ("all_18", "legacy_h7_selected", "legacy_h7_unselected",
                  "ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        row = groups[label]
        lines.append(
            f"| {label} | {row['seed_pairs_vs_random']} | "
            f"{row['physical_residual_seed_wins_vs_random']}/{row['seed_pairs_vs_random']} | "
            f"{row['physical_residual_seed_wins_vs_uniform']}/{row['seed_pairs_vs_uniform']} | "
            f"{row['physical_mse_seed_wins_vs_random']}/{row['seed_pairs_vs_random']} | "
            f"{row['physical_mse_seed_wins_vs_uniform']}/{row['seed_pairs_vs_uniform']} |"
        )
    lines += ["", "## Training accounting", "",
              "All arms use the same 400-epoch maximum, patience 50, optimizer, data and validation-MSE checkpoint rule. Selected epochs can differ by arm. Run-level epochs, measured wall times and parameter counts are in the companion CSV.",
              "", "| Arm | Runs | Selected epoch min | Median | Max |",
              "|---|---:|---:|---:|---:|"]
    for variant in ("physics_true", "projector_random", "allocation_uniform"):
        row = training_summary[variant]
        lines.append(f"| {variant} | {row['runs']} | {row['selected_epoch_min']} | "
                     f"{row['selected_epoch_median']} | {row['selected_epoch_max']} |")
    lines += [
        "",
        "This is a new complete active-path attribution protocol, not a replacement for the archived legacy tables. The original Appendix J gate remains uncertified; per-seed vectors and all unfavorable rows remain available in the V33 evaluation archive.",
    ]
    args.out_md.write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": result["status"], "groups": groups}, indent=2))


if __name__ == "__main__":
    main()
