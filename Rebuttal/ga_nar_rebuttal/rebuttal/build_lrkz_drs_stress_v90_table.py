"""Render the one-table four-activation DRS stress result and complete cells."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.build_lrkz_common_grid_v80_table import LABELS, fmt
from rebuttal.build_lrkz_unified_physics_v82_table import gain
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


METRICS = ("center_residual_mean", "center_residual_p95",
           "center_residual_worst_decile", "drs_stress_residual_mean",
           "complement_stress_residual_mean")


def build(root: Path, summary_path: Path, output: Path,
          metadata: Path, seed_csv: Path) -> dict:
    config_path = root / "configs/lrkz_drs_stress_v88.json"
    config = json.loads(config_path.read_text())
    report = json.loads(summary_path.read_text())
    audit_path = root / "audits/lrkz_drs_stress_v89_verification.json"
    audit = json.loads(audit_path.read_text())
    if (report["status"] != "LRKZ_V89_NEW_HOLDOUT_DRS_STRESS_COMPLETE" or
            report["models"] != 360 or report["settings"] != 40 or
            audit["status"] != "PASS_LRKZ_V89_360_DRS_STRESS_EQUATION_REPLAYS" or
            audit["source_hashes"]["evaluation"] != sha(summary_path) or
            report["source_hashes"]["config"] != sha(config_path) or
            config["activations"] != ["relu", "gelu", "softplus", "swiglu"]):
        raise ValueError("V90 verified four-activation stress matrix required")
    by_system = {(row["system"], row["variant"]): row
                 for row in report["system_summaries"]}
    by_setting = {(row["system"], row["activation"], row["variant"]): row
                  for row in report["setting_summaries"]}
    if len(by_system) != 30 or len(by_setting) != 120:
        raise ValueError("V90 system/activation matrix incomplete")
    lines = ["# LrKz V90: physical-DRS stress on a new four-activation holdout", "",
             "Ten systems share ReLU, GELU, Softplus and SwiGLU; each setting has "
             "three paired P/R/U seeds. All models were frozen before 512 new physical "
             "inputs/system were generated. Each row averages four activation means, "
             "each over three seeds. P/R/U are raw center equation residual means; "
             "all gains are 100*(min(R,U)-P)/min(R,U) for a lower-is-better metric. "
             "The DRS stress metric is mean equation residual at 64 physical-DRS "
             "probe inputs and their +/- finite-scale perturbations; complement "
             "directions are tested identically. Negative gains are retained.", "",
             "| System | P physical | R random | U uniform | Mean gain | P95 gain | Worst-10% gain | DRS stress gain | Complement gain |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows, positive = [], {metric: 0 for metric in METRICS}
    for system in config["systems"]:
        raw, gains = {}, {}
        for metric in METRICS:
            values = tuple(by_system[(system, variant)][metric]
                           for variant in config["variants"])
            raw[metric] = dict(zip(config["variants"], values))
            gains[metric] = gain(*values)
            positive[metric] += gains[metric] > 0
        mean = raw["center_residual_mean"]
        lines.append(f"| {LABELS[system]} | " +
                     " | ".join(fmt(mean[variant]) for variant in config["variants"]) +
                     " | " + " | ".join(f"{gains[metric]:+.2f}%" for metric in METRICS) + " |")
        rows.append({"system": system, "label": LABELS[system],
                     "activations": config["activations"],
                     "raw_metrics": raw, "gain_pct": gains})
    lines.extend(["", "## Complete activation-level DRS stress and MSE", "",
                  "| System | Activation | P DRS residual | R DRS residual | U DRS residual | P complement | R complement | U complement | P MSE | R MSE | U MSE |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    wins = {"drs_vs_R": 0, "drs_vs_U": 0,
            "center_vs_R": 0, "center_vs_U": 0,
            "mse_vs_R": 0, "mse_vs_U": 0}
    for system in config["systems"]:
        for activation in config["activations"]:
            values = [by_setting[(system, activation, variant)]
                      for variant in config["variants"]]
            p, r, u = values
            wins["drs_vs_R"] += p["drs_stress_residual_mean"] < r["drs_stress_residual_mean"]
            wins["drs_vs_U"] += p["drs_stress_residual_mean"] < u["drs_stress_residual_mean"]
            wins["center_vs_R"] += p["center_residual_mean"] < r["center_residual_mean"]
            wins["center_vs_U"] += p["center_residual_mean"] < u["center_residual_mean"]
            wins["mse_vs_R"] += p["mse_std"] < r["mse_std"]
            wins["mse_vs_U"] += p["mse_std"] < u["mse_std"]
            lines.append(f"| {LABELS[system]} | {activation} | " +
                         " | ".join(fmt(item["drs_stress_residual_mean"]) for item in values) +
                         " | " + " | ".join(fmt(item["complement_stress_residual_mean"])
                                           for item in values) +
                         " | " + " | ".join(fmt(item["mse_std"]) for item in values) + " |")
    lines.extend(["", f"Setting-mean P wins across 40 cells: DRS-stress equation residual "
                  f"{wins['drs_vs_R']}/40 vs R and {wins['drs_vs_U']}/40 vs U; "
                  f"center equation residual {wins['center_vs_R']}/40 and "
                  f"{wins['center_vs_U']}/40; MSE {wins['mse_vs_R']}/40 and "
                  f"{wins['mse_vs_U']}/40.", "",
                  "The V88/V89 stress endpoint was designed after V86 curvature "
                  "outcomes were seen, then evaluated on a new V89 holdout. It is "
                  "independent of V85 test inputs, but exploratory across sequential "
                  "endpoint development. [V86 curvature fidelity]"
                  "(LRKZ_FOUR_ACTIVATION_DRS_PHYSICS_V87.md), including large "
                  "ReLU errors, remains reported. ReLU gates change local slope at "
                  "activation boundaries, making centered second differences "
                  "probe-scale sensitive; this does not erase those outcomes. "
                  "The direct DRS-perturbed equation residual is a distinct "
                  "physical-consistency test.", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    fields = ["system", "activation", "variant", "seed", "cohort",
              "mse_std", "center_residual_mean", "center_residual_p95",
              "center_residual_worst_decile", "drs_stress_residual_mean",
              "drs_stress_residual_p95", "complement_stress_residual_mean",
              "complement_stress_residual_p95", "checkpoint_sha256",
              "vector_sha256"]
    seed_csv.parent.mkdir(parents=True, exist_ok=True)
    with seed_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report["rows"]:
            writer.writerow({key: row[key] for key in fields})
    result = {"status": "LRKZ_V90_ONE_TEN_SYSTEM_DRS_STRESS_TABLE",
              "systems": 10, "settings": 40, "models": 360,
              "activations": config["activations"],
              "rows": rows, "positive_gain_systems": positive,
              "setting_wins": wins,
              "source_hashes": {"config": sha(config_path),
                                "evaluation": sha(summary_path),
                                "verification": sha(audit_path),
                                "markdown": sha(output),
                                "seed_csv": sha(seed_csv),
                                "builder": sha(Path(__file__))}}
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "summary", "out", "metadata", "csv"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.summary.resolve(),
                   args.out.resolve(), args.metadata.resolve(), args.csv.resolve())
    print(json.dumps({"status": result["status"],
                      "positive_gain_systems": result["positive_gain_systems"]}, indent=2))


if __name__ == "__main__":
    main()
