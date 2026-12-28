"""Combine V80 and V81 into one ten-system physical-consistency table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.build_lrkz_common_grid_v80_table import LABELS, fmt
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


METRICS = (
    ("mean_residual", "Mean residual gain"),
    ("residual_p95", "P95 gain"),
    ("residual_worst_decile_mean", "Worst-10% gain"),
    ("tangent_defect_mean", "Tangent gain"),
)


def gain(physical: float, random: float, uniform: float) -> float:
    control = min(random, uniform)
    return 100 * (control - physical) / control


def build(root: Path, output: Path, metadata: Path) -> dict:
    v80_path = root / "rebuttal_runs/LRKZ_TEN_SYSTEM_EVAL_V80/summary.json"
    v81_path = root / "rebuttal_runs/LRKZ_PHYSICAL_CONSISTENCY_EVAL_V81/summary.json"
    v80_audit_path = root / "audits/lrkz_common_grid_v80_holdout_verification.json"
    v81_audit_path = root / "audits/lrkz_physical_consistency_v81_verification.json"
    config_path = root / "configs/lrkz_ten_system_common_grid_v80.json"
    v80, v81 = (json.loads(path.read_text()) for path in (v80_path, v81_path))
    v80_audit, v81_audit = (json.loads(path.read_text()) for path in
                            (v80_audit_path, v81_audit_path))
    config = json.loads(config_path.read_text())
    if (v80["status"] != "LRKZ_V80_TEN_SYSTEM_COMMON_GRID_HOLDOUT_COMPLETE" or
            v81["status"] != "LRKZ_V81_TEN_SYSTEM_PHYSICAL_CONSISTENCY_COMPLETE" or
            v80_audit["status"] != "PASS_LRKZ_V80_180_MODEL_VECTOR_AND_EQUATION_REPLAY" or
            v81_audit["status"] != "PASS_LRKZ_V81_180_RESIDUAL_TAIL_AND_TANGENT_REPLAYS" or
            v80_audit["source_hashes"]["evaluation"] != sha(v80_path) or
            v81_audit["source_hashes"]["evaluation"] != sha(v81_path) or
            v80["models"] != 180 or v81["models"] != 180 or
            config["activations"] != ["gelu", "softplus"]):
        raise ValueError("V82 requires complete verified common-grid evidence")
    residual = {row["system"]: row for row in v80["system_summaries"]}
    physical = {(row["system"], row["variant"]): row
                for row in v81["system_summaries"]}
    if set(residual) != set(config["systems"]) or len(physical) != 30:
        raise ValueError("V82 missing ten-system metrics")
    lines = ["# LrKz V82: unified ten-system physical-consistency table", "",
             "All ten systems use GELU and Softplus, three paired seeds per activation, "
             "the same P/R/U modulation architecture within each setting and 512 fresh "
             "solver inputs/system. Each row averages the two activation means; each "
             "activation mean averages three seeds. The P/R/U columns show mean raw "
             "equation residual divided by sqrt(state dimension). Every gain column is "
             "100*(min(R,U)-P)/min(R,U) for its named lower-is-better metric. "
             "Negative gains remain visible. P95 is the per-model residual 95th percentile; "
             "worst-10% is the mean of each model's largest 10% of residuals; tangent "
             "defect measures local linearized equation consistency on 32 fixed inputs.", "",
             "| System | P physical | R random | U uniform | Mean gain | P95 gain | Worst-10% gain | Tangent gain |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    rows, positive = [], {key: 0 for key, _ in METRICS}
    for system in config["systems"]:
        mean = residual[system]["by_variant"]
        p, r, u = (mean[variant]["residual_mean"] for variant in
                   config["variants"])
        gains = {}
        raw_metrics = {}
        for metric, _ in METRICS:
            if metric == "mean_residual":
                values = (p, r, u)
            else:
                values = tuple(physical[(system, variant)][metric] for variant in
                               config["variants"])
            gains[metric] = gain(*values)
            raw_metrics[metric] = dict(zip(config["variants"], values))
            positive[metric] += gains[metric] > 0
        if abs(gains["mean_residual"] -
               residual[system]["physical_gain_vs_best_control_pct"]) > 1e-12:
            raise ValueError(f"V82 mean gain differs from V80: {system}")
        lines.append(f"| {LABELS[system]} | {fmt(p)} | {fmt(r)} | {fmt(u)} | " +
                     " | ".join(f"{gains[key]:+.2f}%" for key, _ in METRICS) + " |")
        rows.append({"system": system, "label": LABELS[system],
                     "activations": config["activations"],
                     "raw_metrics": raw_metrics, "gain_pct": gains})
    lines.extend(["", "Positive P gain vs the better control: " +
                  ", ".join(f"{label} {positive[key]}/10" for key, label in METRICS) + ".", "",
                  "The complete [20-setting P/R/U residual and MSE matrix]"
                  "(result_tables/lrkz_common_grid_v80.md), [per-metric P/R/U tables]"
                  "(result_tables/lrkz_physical_consistency_v81.md), and their "
                  "180-row seed-level CSVs retain all values. Original Appendix H's "
                  "seven settings are separately reported; the common grid is a new "
                  "revised-architecture follow-up. Original three systems use 400 epochs "
                  "and extensions use 250, with equal budgets across arms within each setting.", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    report = {"status": "LRKZ_V82_ONE_TEN_SYSTEM_FOUR_PHYSICS_METRIC_TABLE",
              "systems": 10, "settings": 20, "models": 180,
              "activations": ["gelu", "softplus"],
              "rows": rows, "positive_gain_systems": positive,
              "source_hashes": {"config": sha(config_path),
                                "v80_evaluation": sha(v80_path),
                                "v81_evaluation": sha(v81_path),
                                "v80_verification": sha(v80_audit_path),
                                "v81_verification": sha(v81_audit_path),
                                "markdown": sha(output),
                                "builder": sha(Path(__file__))}}
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "metadata"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root.resolve(), args.out.resolve(), args.metadata.resolve())
    print(json.dumps({"status": report["status"],
                      "positive_gain_systems": report["positive_gain_systems"]}, indent=2))


if __name__ == "__main__":
    main()
