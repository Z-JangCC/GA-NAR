"""Report all seven matched fair-control settings and negative outcomes."""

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
    audit_path = root / "audits/lrkz_fair_controls_v92_verification.json"
    audit = json.loads(audit_path.read_text())
    training = json.loads((root / "configs/lrkz_fair_controls_v91.json").read_text())
    if (summary["status"] != "LRKZ_V92_FAIR_PROJECTOR_EXACT_UNIFORM_NEW_HOLDOUT_COMPLETE" or
            summary["models"] != 63 or summary["settings"] != 7 or
            audit["status"] != "PASS_LRKZ_V92_63_FAIR_CONTROL_VECTOR_AND_UNIFORM_REPLAY" or
            audit["source_hashes"]["evaluation"] != sha(summary_path)):
        raise ValueError("V92 complete fair-control matrix required")
    lookup = {(row["system"], row["activation"], row["variant"]): row
              for row in summary["summaries"]}
    lines = ["# LrKz V92: fair rank-matched random and exact-uniform controls", "",
             "P uses train-derived physical DRS/rho/pi. R uses a seed-specific "
             "independent Haar/QR rank-matched projector and recomputed train-only "
             "physical allocation for that projector. U retains physical DRS/rho "
             "and has an exactly uniform realized pi=(0.5,0.5) at inference. "
             "All arms share the same revised GANR module graph, total parameters, "
             "descriptor-stage budget, frozen descriptor pathway, prediction-stage "
             "trainable capacity and prediction budget. Three paired seeds and "
             "1,000 new solver inputs/system; lower is better. P gain uses the "
             "better of R/U and may be negative.", "",
             "| Appendix H setting | P residual | R residual | U exact residual | P gain | P MSE | R MSE | U MSE |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    wins = {"residual_vs_R": 0, "residual_vs_U": 0,
            "mse_vs_R": 0, "mse_vs_U": 0}
    for system, activations in training["systems"].items():
        for activation in activations:
            values = [lookup[(system, activation, variant)]
                      for variant in training["variants"]]
            p, r, u = values
            wins["residual_vs_R"] += p["residual_mean"] < r["residual_mean"]
            wins["residual_vs_U"] += p["residual_mean"] < u["residual_mean"]
            wins["mse_vs_R"] += p["mse_mean"] < r["mse_mean"]
            wins["mse_vs_U"] += p["mse_mean"] < u["mse_mean"]
            physical_gain = gain(p["residual_mean"], r["residual_mean"], u["residual_mean"])
            lines.append(f"| {LABELS[system]} {activation} | " +
                         " | ".join(fmt(row["residual_mean"]) for row in values) +
                         f" | {physical_gain:+.2f}% | " +
                         " | ".join(fmt(row["mse_mean"]) for row in values) + " |")
    lines.extend(["", f"P setting-mean residual wins: {wins['residual_vs_R']}/7 "
                  f"versus R, {wins['residual_vs_U']}/7 versus exact U. "
                  f"MSE wins: {wins['mse_vs_R']}/7 versus R, "
                  f"{wins['mse_vs_U']}/7 versus exact U.", "",
                  "This is a new two-stage training protocol, not a retroactive "
                  "replacement of submitted Appendix H or a certification of "
                  "the original Appendix J geometry banks. The seed-level CSV "
                  "and 63 archived prediction vectors retain all cells.", ""])
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    fields = ["system", "activation", "variant", "seed",
              "residual_mean", "residual_p95", "mse_std",
              "uniform_inference_max_abs_deviation",
              "checkpoint_sha256", "labels_sha256",
              "prediction_vectors_sha256"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({key: row[key] for key in fields})
    report = {"status": "LRKZ_V92_FULL_FAIR_CONTROL_TABLE_RENDERED",
              "settings": 7, "models": 63, "setting_mean_wins": wins,
              "uniform_inference_exact": summary["uniform_inference_exact"],
              "source_hashes": {"evaluation": sha(summary_path),
                                "verification": sha(audit_path),
                                "markdown": sha(markdown_path),
                                "seed_csv": sha(csv_path),
                                "builder": sha(Path(__file__))}}
    markdown_path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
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
