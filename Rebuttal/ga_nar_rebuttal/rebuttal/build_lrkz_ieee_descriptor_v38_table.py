"""Summarize all frozen IEEE descriptor-correspondence interventions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS


MODES = ["natural", "pi_uniform", "pi_shuffled", "rho_pi_shuffled"]


def reduction(control: float, natural: float) -> float:
    return 100.0 * (control - natural) / control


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
    if (evaluated["status"] != "LRKZ_V38_FROZEN_IEEE_DESCRIPTOR_INTERVENTIONS_EVALUATED" or
            evaluated["models"] != 18 or evaluated["modes"] != MODES or
            verified["status"] != "PASS_LRKZ_V38_18_FROZEN_MODELS_FOUR_MODE_VECTOR_REPLAY" or
            verified["models"] != 18 or verified["modes"] != MODES):
        raise ValueError("V38 full vector replay required")
    summary = {(row["activation"], row["mode"]): row for row in evaluated["summaries"]}
    rows = []
    for activation in ACTIVATIONS:
        natural = summary[(activation, "natural")]
        row = {"activation": activation,
               "natural_residual": natural["residual_mean"],
               "natural_mse": natural["mse_mean"]}
        for mode in MODES[1:]:
            control = summary[(activation, mode)]
            row[f"{mode}_residual"] = control["residual_mean"]
            row[f"{mode}_mse"] = control["mse_mean"]
            row[f"natural_residual_reduction_vs_{mode}_pct"] = reduction(
                control["residual_mean"], natural["residual_mean"])
            row[f"natural_mse_reduction_vs_{mode}_pct"] = reduction(
                control["mse_mean"], natural["mse_mean"])
        rows.append(row)
    result = {"status": "LRKZ_V38_COMPLETE_FROZEN_DESCRIPTOR_INTERVENTION_TABLE",
              "models": 18, "activations": 6, "modes": MODES,
              "rows": rows, "comparisons": verified["comparisons"],
              "primary_metric": "raw-equation residual",
              "model_weights_and_projector_fixed": True,
              "original_appendix_j_certified": False,
              "claim_boundary": "Frozen-model input-correspondence intervention on a new IEEE holdout; does not replace the retrained random-projector or uniform-allocation controls or certify submitted Appendix J."}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# LrKz V38: frozen IEEE descriptor correspondence",
        "",
        "Six activations, three paired seeds, 1,000 new solver inputs. Each mode uses the same frozen physical-projector checkpoint and natural beta; lower residual is better. Positive percentages favor natural predicted descriptors.",
        "",
        "| Activation | Natural residual | Uniform pi | vs uniform | Shuffled pi | vs shuffled pi | Shuffled rho/pi | vs shuffled rho/pi |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['activation']} | {row['natural_residual']:.6g} | "
            f"{row['pi_uniform_residual']:.6g} | {row['natural_residual_reduction_vs_pi_uniform_pct']:+.2f}% | "
            f"{row['pi_shuffled_residual']:.6g} | {row['natural_residual_reduction_vs_pi_shuffled_pct']:+.2f}% | "
            f"{row['rho_pi_shuffled_residual']:.6g} | "
            f"{row['natural_residual_reduction_vs_rho_pi_shuffled_pct']:+.2f}% |"
        )
    lines += ["", "## Complete paired direction", "",
              "| Intervention | Natural residual mean-cell wins | Natural residual seed wins | Natural MSE mean-cell wins | Natural MSE seed wins |",
              "|---|---:|---:|---:|---:|"]
    for mode in MODES[1:]:
        row = verified["comparisons"][mode]
        lines.append(
            f"| {mode} | {row['natural_residual_mean_cell_wins']}/6 | "
            f"{row['natural_residual_seed_wins']}/18 | "
            f"{row['natural_mse_mean_cell_wins']}/6 | "
            f"{row['natural_mse_seed_wins']}/18 |"
        )
    lines += ["", "All 18 checkpoint/seed rows, four-mode MSE/residual values, fixed permutations and vector hashes are in the companion CSV and evaluation archive. This intervention tests learned input correspondence within frozen physical models; it does not prove universal superiority to separately trained random projectors."]
    args.out_md.write_text("\n".join(lines) + "\n")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["activation", "seed", "mode", "mse_std", "residual_mean",
              "checkpoint_sha256", "labels_sha256", "vectors_sha256", "permutation_sha256"]
    with args.out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in evaluated["rows"]:
            for mode in MODES:
                writer.writerow({"activation": row["activation"], "seed": row["seed"],
                                 "mode": mode, "mse_std": row["values"][mode]["mse_std"],
                                 "residual_mean": row["values"][mode]["residual_mean"],
                                 "checkpoint_sha256": row["checkpoint_sha256"],
                                 "labels_sha256": row["labels_sha256"],
                                 "vectors_sha256": row["vectors_sha256"],
                                 "permutation_sha256": row["permutation_sha256"]})
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
