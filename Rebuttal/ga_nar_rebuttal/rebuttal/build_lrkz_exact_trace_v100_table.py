"""Render all seven exact-trace H7 comparisons and 63 seed-level outcomes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.build_lrkz_common_grid_v80_table import LABELS, fmt
from rebuttal.build_lrkz_unified_physics_v82_table import gain
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def build(root: Path, summary_path: Path, markdown_path: Path,
          csv_path: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    audit_path = root / "audits/lrkz_exact_trace_v100_verification.json"
    audit = json.loads(audit_path.read_text())
    training = json.loads((root / "configs/lrkz_exact_trace_training_v99.json").read_text())
    if (summary["status"] != "LRKZ_V100_EXACT_TRACE_FAIR_CONTROL_NEW_HOLDOUT_COMPLETE" or
            summary["models"] != 63 or summary["settings"] != 7 or
            audit["status"] != "PASS_LRKZ_V100_63_EXACT_TRACE_VECTOR_AND_UNIFORM_REPLAY" or
            audit["source_hashes"]["evaluation"] != sha(summary_path)):
        raise ValueError("V100 complete verified fair-control matrix required")
    lookup = {(row["system"], row["activation"], row["variant"]): row
              for row in summary["summaries"]}
    lines = ["# LrKz V100: exact-trace physical versus matched R and exact U", "",
             "P uses physical DRS and exact train-only response traces. R uses "
             "the same-rank independently seeded QR projector with its own "
             "recomputed exact train-only response allocation. U keeps physical "
             "DRS/rho and realizes pi=(0.5,0.5) at inference. All arms share "
             "the same revised GANR graph, two-stage training rule, paired seeds "
             "and validation selection. Three seeds and 1,000 fresh inputs/system; "
             "lower residual/MSE is better. P gain is versus the better R/U "
             "residual and may be negative. Pi-fit is train-center geometry "
             "validation RMSE divided by the constant-target RMSE.", "",
             "| Appendix H setting | P residual | R residual | U residual | P gain | P MSE | R MSE | U MSE | P pi-fit |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    wins = {"residual_vs_R": 0, "residual_vs_U": 0,
            "mse_vs_R": 0, "mse_vs_U": 0}
    for system, activations in training["systems"].items():
        for activation in activations:
            p, r, u = [lookup[(system, activation, variant)]
                       for variant in training["variants"]]
            wins["residual_vs_R"] += p["residual_mean"] < r["residual_mean"]
            wins["residual_vs_U"] += p["residual_mean"] < u["residual_mean"]
            wins["mse_vs_R"] += p["mse_mean"] < r["mse_mean"]
            wins["mse_vs_U"] += p["mse_mean"] < u["mse_mean"]
            physical_gain = gain(p["residual_mean"], r["residual_mean"],
                                 u["residual_mean"])
            lines.append(f"| {LABELS[system]} {activation} | " +
                         " | ".join(fmt(row["residual_mean"]) for row in (p, r, u)) +
                         f" | {physical_gain:+.2f}% | " +
                         " | ".join(fmt(row["mse_mean"]) for row in (p, r, u)) +
                         f" | {p['descriptor_val_pi_fit_ratio_mean']:.3f} |")
    lines.extend(["", f"P setting-mean residual wins: {wins['residual_vs_R']}/7 "
                  f"versus R, {wins['residual_vs_U']}/7 versus exact U. "
                  f"MSE wins: {wins['mse_vs_R']}/7 versus R, "
                  f"{wins['mse_vs_U']}/7 versus exact U.", "",
                  "The V100 matrix is a new target-estimation/training protocol. "
                  "It does not replace submitted Appendix H or certify the "
                  "original Appendix J banks. All seed-level cells, including "
                  "unfavorable outcomes, are retained in the CSV and vector archive.", ""])
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    fields = ["system", "activation", "variant", "seed",
              "residual_mean", "residual_p95", "mse_std",
              "descriptor_val_pi_fit_ratio",
              "uniform_inference_max_abs_deviation",
              "checkpoint_sha256", "labels_sha256",
              "prediction_vectors_sha256"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({key: row[key] for key in fields})
    report = {"status": "LRKZ_V100_COMPLETE_EXACT_TRACE_CONTROL_TABLE_RENDERED",
              "settings": 7, "models": 63, "setting_mean_wins": wins,
              "uniform_inference_exact": summary["uniform_inference_exact"],
              "source_hashes": {"evaluation": sha(summary_path),
                                "verification": sha(audit_path),
                                "markdown": sha(markdown_path),
                                "seed_csv": sha(csv_path),
                                "builder": sha(Path(__file__))}}
    markdown_path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "summary", "markdown", "csv"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.summary.resolve(),
                   args.markdown.resolve(), args.csv.resolve())
    print(json.dumps({"status": result["status"],
                      "setting_mean_wins": result["setting_mean_wins"]}, indent=2))


if __name__ == "__main__":
    main()
