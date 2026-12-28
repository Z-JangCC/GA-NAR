"""Summarize matched-arm descriptor shuffle penalties on the V39 holdout."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS


MODES = ["natural", "pi_shuffled", "rho_pi_shuffled"]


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
    if (evaluated["status"] != "LRKZ_V39_MATCHED_ARM_DESCRIPTOR_SHUFFLE_EVALUATED" or
            evaluated["models"] != 54 or evaluated["modes"] != MODES or
            verified["status"] != "PASS_LRKZ_V39_54_MATCHED_ARM_SHUFFLE_VECTOR_REPLAY" or
            verified["models"] != 54 or verified["modes"] != MODES):
        raise ValueError("V39 complete matched-arm vector verification required")
    rows = []
    for activation in ACTIVATIONS:
        part = [row for row in evaluated["rows"] if row["activation"] == activation]
        if len(part) != 9:
            raise ValueError(f"V39 activation coverage incomplete: {activation}")
        entry = {"activation": activation}
        for variant in VARIANTS:
            arm = [row for row in part if row["variant"] == variant]
            for mode in MODES[1:]:
                entry[f"{variant}_{mode}_residual_penalty_pct"] = statistics.mean(
                    row["values"][mode]["residual_penalty_pct"] for row in arm)
                entry[f"{variant}_{mode}_mse_penalty_pct"] = statistics.mean(
                    row["values"][mode]["mse_penalty_pct"] for row in arm)
        for mode in MODES[1:]:
            for variant in ("projector_random", "allocation_uniform"):
                entry[f"physical_minus_{variant}_{mode}_residual_penalty_pct_points"] = (
                    entry[f"physics_true_{mode}_residual_penalty_pct"] -
                    entry[f"{variant}_{mode}_residual_penalty_pct"])
        rows.append(entry)
    result = {
        "status": "LRKZ_V39_COMPLETE_MATCHED_ARM_CORRESPONDENCE_TABLE",
        "models": 54, "activations": 6, "modes": MODES,
        "rows": rows, "interactions": verified["interactions"],
        "primary_effect": "per-model percent residual penalty from pi shuffle, physical minus control within activation and seed",
        "model_weights_and_projector_fixed_within_each_arm": True,
        "original_appendix_j_certified": False,
        "claim_boundary": "Fresh-holdout matched-arm shuffle penalties distinguish physical-model input correspondence from generic random/uniform controller sensitivity. Retain all six activations and all seeds; no submitted gate certification."
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# LrKz V39: matched-arm IEEE descriptor correspondence",
        "",
        "Frozen V36 physical, rank-matched random and uniform-allocation models on 1,000 new real-solver inputs. Each arm uses the same fixed derangement per seed. Entries are mean percent increases in raw-equation residual after shuffling predicted pi; a positive physical-minus-control difference favors physics-derived correspondence.",
        "",
        "| Activation | Physical pi penalty | Random pi penalty | Uniform pi penalty | Physical minus random | Physical minus uniform |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['activation']} | {row['physics_true_pi_shuffled_residual_penalty_pct']:+.3f}% | "
            f"{row['projector_random_pi_shuffled_residual_penalty_pct']:+.3f}% | "
            f"{row['allocation_uniform_pi_shuffled_residual_penalty_pct']:+.3f}% | "
            f"{row['physical_minus_projector_random_pi_shuffled_residual_penalty_pct_points']:+.3f} pp | "
            f"{row['physical_minus_allocation_uniform_pi_shuffled_residual_penalty_pct_points']:+.3f} pp |"
        )
    lines += ["", "## Difference-in-differences direction", "",
              "| Intervention and comparator arm | Physical larger penalty: activation means | Physical larger penalty: paired seeds | Mean difference |",
              "|---|---:|---:|---:|"]
    for mode in MODES[1:]:
        for variant in ("projector_random", "allocation_uniform"):
            row = verified["interactions"][f"{mode}_vs_{variant}"]
            lines.append(
                f"| {mode} vs {variant} | {row['physical_penalty_mean_cell_wins']}/6 | "
                f"{row['physical_penalty_seed_wins']}/18 | "
                f"{row['mean_difference_pct_points']:+.3f} pp |"
            )
    lines += ["", "The companion CSV contains all 54 model/seed rows and natural, pi-shuffled, and jointly shuffled MSE/residual values with vector hashes. This inference-only test complements, but does not replace, the separately trained V37 random-projector and uniform-allocation controls."]
    args.out_md.write_text("\n".join(lines) + "\n")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["activation", "variant", "seed", "mode", "mse_std", "residual_mean",
              "residual_penalty_pct", "mse_penalty_pct", "checkpoint_sha256",
              "labels_sha256", "vectors_sha256", "permutation_sha256"]
    with args.out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in evaluated["rows"]:
            for mode in MODES:
                values = row["values"][mode]
                writer.writerow({"activation": row["activation"], "variant": row["variant"],
                                 "seed": row["seed"], "mode": mode,
                                 "mse_std": values["mse_std"],
                                 "residual_mean": values["residual_mean"],
                                 "residual_penalty_pct": values.get("residual_penalty_pct"),
                                 "mse_penalty_pct": values.get("mse_penalty_pct"),
                                 "checkpoint_sha256": row["checkpoint_sha256"],
                                 "labels_sha256": row["labels_sha256"],
                                 "vectors_sha256": row["vectors_sha256"],
                                 "permutation_sha256": row["permutation_sha256"]})
    print(json.dumps({"status": result["status"], "interactions": result["interactions"]}, indent=2))


if __name__ == "__main__":
    main()
