"""Build complete four-arm IEEE distribution-matched control table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS


VARIANTS = ["physics_true", "projector_random", "random_quantile_matched", "allocation_uniform"]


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
    if (evaluated["status"] != "LRKZ_V41_FOUR_ARM_IEEE_NEW_HOLDOUT_EVALUATED" or
            evaluated["models"] != 72 or evaluated["variants"] != VARIANTS or
            verified["status"] != "PASS_LRKZ_V41_72_FOUR_ARM_IEEE_VECTOR_REPLAY" or
            verified["models"] != 72):
        raise ValueError("V41 complete four-arm vector verification required")
    lookup = {(row["activation"], row["variant"]): row for row in evaluated["summaries"]}
    rows = []
    for activation in ACTIVATIONS:
        entry = {"activation": activation}
        physical = lookup[(activation, "physics_true")]
        for variant in VARIANTS:
            source = lookup[(activation, variant)]
            entry[f"{variant}_mse_mean"] = source["mse_mean"]
            entry[f"{variant}_residual_mean"] = source["residual_mean"]
            entry[f"{variant}_pi_prediction_dominant_sd_mean"] = source["pi_prediction_dominant_sd_mean"]
            if variant != "physics_true":
                entry[f"physical_residual_reduction_vs_{variant}_pct"] = reduction(
                    source["residual_mean"], physical["residual_mean"])
                entry[f"physical_mse_reduction_vs_{variant}_pct"] = reduction(
                    source["mse_mean"], physical["mse_mean"])
        rows.append(entry)
    result = {"status": "LRKZ_V41_COMPLETE_FOUR_ARM_DISTRIBUTION_MATCHED_TABLE",
              "models": 72, "activations": 6, "variants": VARIANTS,
              "primary_metric": "raw-equation residual",
              "rows": rows, "comparisons": verified["comparisons"],
              "holdout_used_for_selection": False,
              "original_appendix_j_certified": False,
              "claim_boundary": "V40 quantile-matched random pi is an additional nonphysical train-marginal control; V41 compares all arms on a new solver holdout. It does not replace the exact-random physical-allocation control or certify submitted Appendix J."}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# LrKz V41: IEEE physical versus distribution-matched random allocation",
        "",
        "Six activations, three paired seeds and 1,000 new real-solver inputs. P: physical projector/physical pi; R: rank-matched random projector with exact recomputed physical pi; Q: the same random projector with pi train marginal quantile-matched to P; U: physical projector with active uniform-pi supervision. Lower is better. Q is an additional nonphysical marginal control, not a physically correct allocation target for its random projector.",
        "",
        "| Activation | Residual P | Residual R | Residual Q | Residual U | P vs Q | MSE P | MSE Q | pi SD P | pi SD Q |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['activation']} | {row['physics_true_residual_mean']:.6g} | "
            f"{row['projector_random_residual_mean']:.6g} | "
            f"{row['random_quantile_matched_residual_mean']:.6g} | "
            f"{row['allocation_uniform_residual_mean']:.6g} | "
            f"{row['physical_residual_reduction_vs_random_quantile_matched_pct']:+.2f}% | "
            f"{row['physics_true_mse_mean']:.6g} | "
            f"{row['random_quantile_matched_mse_mean']:.6g} | "
            f"{row['physics_true_pi_prediction_dominant_sd_mean']:.6g} | "
            f"{row['random_quantile_matched_pi_prediction_dominant_sd_mean']:.6g} |"
        )
    lines += ["", "## Complete paired direction", "",
              "| Comparator | Physical residual mean-cell wins | Residual seed wins | MSE mean-cell wins | MSE seed wins |",
              "|---|---:|---:|---:|---:|"]
    for variant in VARIANTS[1:]:
        row = verified["comparisons"][variant]
        lines.append(f"| {variant} | {row['physical_residual_mean_cell_wins']}/6 | "
                     f"{row['physical_residual_seed_wins']}/18 | "
                     f"{row['physical_mse_mean_cell_wins']}/6 | {row['physical_mse_seed_wins']}/18 |")
    lines += ["", "All 72 checkpoint/seed outcomes, both metrics, predicted pi standard deviations and vector hashes are in the companion CSV. The original Appendix J gate remains uncertified."]
    args.out_md.write_text("\n".join(lines) + "\n")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ("activation", "variant", "seed", "count", "mse_std", "residual_mean",
              "pi_prediction_dominant_sd", "checkpoint_sha256",
              "training_metrics_sha256", "labels_sha256", "vectors_sha256")
    with args.out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in evaluated["rows"])
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
