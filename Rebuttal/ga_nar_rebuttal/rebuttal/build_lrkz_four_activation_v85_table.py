"""Render all forty common-activation P/R/U settings and system means."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.build_lrkz_common_grid_v80_table import LABELS, fmt
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def build(root: Path, summary_path: Path, markdown_path: Path,
          csv_path: Path) -> dict:
    config_path = root / "configs/lrkz_four_activation_grid_v85.json"
    config = json.loads(config_path.read_text())
    summary = json.loads(summary_path.read_text())
    audit_path = root / "audits/lrkz_four_activation_v85_holdout_verification.json"
    audit = json.loads(audit_path.read_text())
    if (summary["status"] != "LRKZ_V85_TEN_SYSTEM_FOUR_ACTIVATION_HOLDOUT_COMPLETE" or
            summary["models"] != 360 or summary["settings"] != 40 or
            audit["status"] != "PASS_LRKZ_V85_360_MODEL_VECTOR_AND_EQUATION_REPLAY" or
            audit["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["source_hashes"]["config"] != sha(config_path)):
        raise ValueError("V85 verified full matrix required")
    by_system = {row["system"]: row for row in summary["system_summaries"]}
    by_setting = {(row["system"], row["activation"], row["variant"]): row
                  for row in summary["setting_summaries"]}
    if len(by_system) != 10 or len(by_setting) != 120:
        raise ValueError("V85 system/activation summaries incomplete")
    lines = ["# LrKz V85: ten-system common four-activation P/R/U grid", "",
             "Every system uses ReLU, GELU, Softplus and SwiGLU, three paired seeds "
             "per activation and 512 fresh physical test inputs/system. The revised "
             "GANR graph, capacity, training budget and selection rule match across "
             "P/R/U within each setting. Original systems use 400 epochs, "
             "extensions 250. Lower is better. Each system row averages four activation "
             "means; each activation mean averages three seeds. P gain vs best control "
             "is 100*(min(R,U)-P)/min(R,U). Negative gains are retained.", "",
             "## Unified system means: physical residual / sqrt(state dimension)", "",
             "| System | P physical | R random | U uniform | P gain vs best control |",
             "|---|---:|---:|---:|---:|"]
    for system in config["systems"]:
        row = by_system[system]
        scores = row["by_variant"]
        p, r, u = (scores[variant]["residual_mean"] for variant in
                   config["variants"])
        lines.append(f"| {LABELS[system]} | {fmt(p)} | {fmt(r)} | {fmt(u)} | "
                     f"{row['physical_gain_vs_best_control_pct']:+.2f}% |")
    lines.extend(["", "## Complete activation-level matrix", "",
                  "| System | Activation | P residual | R residual | U residual | P MSE | R MSE | U MSE |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    wins = {"residual_vs_R": 0, "residual_vs_U": 0,
            "mse_vs_R": 0, "mse_vs_U": 0}
    for system in config["systems"]:
        for activation in config["activations"]:
            values = [by_setting[(system, activation, variant)]
                      for variant in config["variants"]]
            p, r, u = values
            wins["residual_vs_R"] += p["residual_mean"] < r["residual_mean"]
            wins["residual_vs_U"] += p["residual_mean"] < u["residual_mean"]
            wins["mse_vs_R"] += p["mse_mean"] < r["mse_mean"]
            wins["mse_vs_U"] += p["mse_mean"] < u["mse_mean"]
            lines.append(f"| {LABELS[system]} | {activation} | " +
                         " | ".join(fmt(row["residual_mean"]) for row in values) +
                         " | " + " | ".join(fmt(row["mse_mean"]) for row in values) + " |")
    lines.extend(["", f"P setting-mean wins across all 40 cells: physical residual "
                  f"{wins['residual_vs_R']}/40 vs R and {wins['residual_vs_U']}/40 vs U; "
                  f"MSE {wins['mse_vs_R']}/40 vs R and {wins['mse_vs_U']}/40 vs U.", "",
                  "The original Appendix H seven settings remain separately archived. "
                  "This is a new common-activation follow-up, not a relabeling of "
                  "submitted checkpoints.", ""])
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    fields = ["system", "activation", "variant", "seed", "cohort",
              "training_epochs", "residual_mean", "mse_std",
              "checkpoint_sha256", "labels_sha256", "vector_sha256"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({key: row[key] for key in fields})
    result = {"status": "LRKZ_V85_FOUR_ACTIVATION_TABLE_RENDERED",
              "systems": 10, "settings": 40, "models": 360,
              "activations": config["activations"],
              "setting_mean_wins": wins,
              "system_rows": summary["system_summaries"],
              "source_hashes": {"config": sha(config_path),
                                "evaluation": sha(summary_path),
                                "verification": sha(audit_path),
                                "markdown": sha(markdown_path),
                                "seed_csv": sha(csv_path),
                                "builder": sha(Path(__file__))}}
    markdown_path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return result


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
