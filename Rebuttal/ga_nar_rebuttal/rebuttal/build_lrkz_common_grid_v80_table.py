"""Render the unified ten-system P/R/U table and complete 20-setting matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


LABELS = {
    "ieee118_acpf": "IEEE-118",
    "kuramoto64": "Kuramoto",
    "nonlinear_heat_fem": "Heat FEM",
    "coupled_duffing": "Duffing",
    "allen_cahn_2d": "Allen-Cahn",
    "shallow_water_2d": "Shallow water",
    "nonlinear_resistor_4x4": "Resistor",
    "reaction_network_8": "Reaction-8",
    "elastic_membrane_5x5": "Membrane-25",
    "poisson_boltzmann_6x6": "PB-36",
}


def fmt(value: float) -> str:
    return f"{value:.5g}"


def build(root: Path, summary_path: Path, markdown_path: Path,
          csv_path: Path) -> dict:
    config_path = root / "configs/lrkz_ten_system_common_grid_v80.json"
    config = json.loads(config_path.read_text())
    summary = json.loads(summary_path.read_text())
    audit_path = root / "audits/lrkz_common_grid_v80_holdout_verification.json"
    audit = json.loads(audit_path.read_text())
    if (summary["status"] != "LRKZ_V80_TEN_SYSTEM_COMMON_GRID_HOLDOUT_COMPLETE" or
            summary["models"] != 180 or summary["settings"] != 20 or
            audit["status"] != "PASS_LRKZ_V80_180_MODEL_VECTOR_AND_EQUATION_REPLAY" or
            audit["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["source_hashes"]["config"] != sha(config_path) or
            config["activations"] != ["gelu", "softplus"]):
        raise ValueError("V80 full ten-system evidence not verified")
    by_system = {row["system"]: row for row in summary["system_summaries"]}
    by_setting = {(row["system"], row["activation"], row["variant"]): row
                  for row in summary["setting_summaries"]}
    if set(by_system) != set(config["systems"]) or len(by_setting) != 60:
        raise ValueError("V80 setting/system summaries incomplete")
    lines = ["# LrKz V80: ten-system common GELU/Softplus P/R/U grid", "",
             "Every system was evaluated with both GELU and Softplus, three paired seeds, "
             "the same revised GANR modulation architecture within each system, and "
             "512 newly generated physical test inputs. Within each system and activation "
             "the three arms have identical capacity, epochs and checkpoint selection. "
             "Original three systems use 400 epochs; seven supplementary systems use "
             "250 epochs. Lower residual is better. One system row averages the two "
             "activation setting means equally; each setting mean averages three seeds.", "",
             "P gain vs best control = 100*(min(R,U)-P)/min(R,U), from the system "
             "residual means. Negative gains are retained.", "",
             "## Unified system table: physical residual / sqrt(state dimension)", "",
             "| System | P physical | R random | U uniform | P gain vs best control |",
             "|---|---:|---:|---:|---:|"]
    for system in config["systems"]:
        row = by_system[system]
        scores = row["by_variant"]
        p, r, u = (scores[variant]["residual_mean"] for variant in
                   config["variants"])
        gain = 100 * (min(r, u) - p) / min(r, u)
        if not math.isclose(gain, row["physical_gain_vs_best_control_pct"],
                            rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"V80 physical-gain formula mismatch: {system}")
        lines.append(f"| {LABELS[system]} | {fmt(p)} | {fmt(r)} | {fmt(u)} | {gain:+.2f}% |")
    lines.extend(["", "## Complete activation-level matrix", "",
                  "| System | Activation | P residual | R residual | U residual | P MSE | R MSE | U MSE |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    counts = {"residual_vs_R": 0, "residual_vs_U": 0,
              "mse_vs_R": 0, "mse_vs_U": 0}
    for system in config["systems"]:
        for activation in config["activations"]:
            scores = [by_setting[(system, activation, variant)]
                      for variant in config["variants"]]
            p, r, u = scores
            counts["residual_vs_R"] += p["residual_mean"] < r["residual_mean"]
            counts["residual_vs_U"] += p["residual_mean"] < u["residual_mean"]
            counts["mse_vs_R"] += p["mse_mean"] < r["mse_mean"]
            counts["mse_vs_U"] += p["mse_mean"] < u["mse_mean"]
            lines.append(f"| {LABELS[system]} | {activation} | " +
                         " | ".join(fmt(row["residual_mean"]) for row in scores) +
                         " | " + " | ".join(fmt(row["mse_mean"]) for row in scores) + " |")
    lines.extend(["", f"Across all 20 setting means: P residual wins "
                  f"{counts['residual_vs_R']}/20 versus R and {counts['residual_vs_U']}/20 "
                  f"versus U; standardized MSE wins {counts['mse_vs_R']}/20 versus R "
                  f"and {counts['mse_vs_U']}/20 versus U.", "",
                  "The original seven Appendix H settings, including ReLU and SwiGLU, "
                  "remain reported separately. This common grid is a new follow-up "
                  "with revised architecture; it does not relabel the submitted results.", ""])
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    fieldnames = ["system", "activation", "variant", "seed", "cohort",
                  "training_epochs", "residual_mean", "mse_std",
                  "checkpoint_sha256", "labels_sha256", "vector_sha256"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({key: row[key] for key in fieldnames})
    result = {"status": "LRKZ_V80_UNIFIED_TEN_SYSTEM_TABLE_RENDERED",
              "systems": 10, "settings": 20, "models": 180,
              "activations": config["activations"],
              "setting_mean_wins": counts,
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
                      "systems": result["systems"],
                      "setting_mean_wins": result["setting_mean_wins"]}, indent=2))


if __name__ == "__main__":
    main()
