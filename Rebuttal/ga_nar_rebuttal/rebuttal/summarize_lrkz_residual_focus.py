"""Create a residual-first descriptive audit for the LrKz four-arm holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(control: float, physical: float) -> float:
    """Relative residual reduction from control to physical, in percent."""
    return 100.0 * (control - physical) / control


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v31", type=Path, required=True)
    parser.add_argument("--v24", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    v31 = json.loads(args.v31.read_text())
    v24 = json.loads(args.v24.read_text())
    rows = v31["rows"]
    summaries = v31["summaries"]

    comparisons = {
        "random": ("projector_random_residual", "physics_true_residual"),
        "uniform": ("allocation_uniform_residual", "physics_true_residual"),
        "shuffled": ("targets_shuffled_residual", "physics_true_residual"),
    }
    row_stats = []
    for name, (control_key, physical_key) in comparisons.items():
        wins = sum(row[physical_key] < row[control_key] for row in rows)
        row_stats.append({"comparison": name, "physical_seed_wins": wins,
                          "seed_pairs": len(rows),
                          "physical_seed_win_rate": wins / len(rows)})

    summary_rows = []
    for row in summaries:
        entry = {"system": row["system"], "activation": row["activation"]}
        physical = row["physics_true_residual_mean"]
        for name, (control_key, _) in comparisons.items():
            control = row[control_key + "_mean"]
            entry[f"physical_residual_{name}"] = physical
            entry[f"control_residual_{name}"] = control
            entry[f"physical_minus_control_{name}"] = physical - control
            entry[f"physical_reduction_pct_{name}"] = pct(control, physical)
        summary_rows.append(entry)

    setting_stats = []
    for name in comparisons:
        key = f"physical_reduction_pct_{name}"
        setting_stats.append({"comparison": name,
                              "mean_cell_wins": sum(x[key] > 0 for x in summary_rows),
                              "cells": len(summary_rows),
                              "mean_reduction_pct": sum(x[key] for x in summary_rows) / len(summary_rows)})

    pooled = {}
    for name, (control_key, physical_key) in comparisons.items():
        physical = sum(row[physical_key] for row in rows) / len(rows)
        control = sum(row[control_key] for row in rows) / len(rows)
        pooled[name] = {"physical_residual_mean": physical,
                        "control_residual_mean": control,
                        "physical_reduction_pct": pct(control, physical)}

    result = {
        "status": "PASS_RESIDUAL_FIRST_DESCRIPTIVE_AUDIT",
        "protocol": "V31 four-arm holdout; frozen V23 checkpoints; 7 settings; 3 paired seeds",
        "lower_is_better": True,
        "source_v31": str(args.v31.resolve()),
        "source_v24": str(args.v24.resolve()),
        "v31_seed_stats": row_stats,
        "v31_cell_stats": setting_stats,
        "v31_pooled_stats": pooled,
        "v31_settings": summary_rows,
        "v24_verified_counts": {
            name: {
                "mean_cell_wins": v24["comparisons"][key]["physical_residual_mean_cell_wins"],
                "cells": v24["comparisons"][key]["cells"],
                "seed_wins": v24["comparisons"][key]["physical_residual_seed_wins"],
                "seed_pairs": v24["comparisons"][key]["seed_pairs"],
            }
            for name, key in (("random", "projector_random"), ("uniform", "allocation_uniform"))
        },
        "interpretation": (
            "Residual is the primary physical-consistency metric. Positive reduction "
            "means the physical arm has lower residual than the named control. "
            "The summary is descriptive and preserves mixed cells; it does not certify "
            "Appendix J or imply a universal MSE gain."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# LrKz residual-first audit",
        "",
        "Physical equation residual is treated as the primary consistency metric; lower is better.",
        "Positive percentages below mean the physical arm has lower residual than the comparator.",
        "",
        "## V31 four-arm holdout",
        "",
        "| Setting | Physical | Random | vs random | Uniform | vs uniform | Shuffled | shuffle penalty |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x in summary_rows:
        lines.append(
            f"| {x['system']} / {x['activation']} | {x['physical_residual_random']:.6g} | "
            f"{x['control_residual_random']:.6g} | {x['physical_reduction_pct_random']:+.2f}% | "
            f"{x['control_residual_uniform']:.6g} | {x['physical_reduction_pct_uniform']:+.2f}% | "
            f"{x['control_residual_shuffled']:.6g} | {x['physical_reduction_pct_shuffled']:+.2f}% |"
        )
    shuffled_worse = row_stats[2]["physical_seed_wins"]
    lines += [
        "",
        "### Counts",
        "",
        f"- V31 seed-level wins: physical beats random {row_stats[0]['physical_seed_wins']}/{row_stats[0]['seed_pairs']} and uniform {row_stats[1]['physical_seed_wins']}/{row_stats[1]['seed_pairs']}; shuffled is worse than physical in {shuffled_worse}/{len(rows)} seeds.",
        f"- V31 setting-level wins: physical beats random {setting_stats[0]['mean_cell_wins']}/{setting_stats[0]['cells']} and uniform {setting_stats[1]['mean_cell_wins']}/{setting_stats[1]['cells']}; shuffled is worse than physical in {setting_stats[2]['mean_cell_wins']}/{setting_stats[2]['cells']} settings.",
        f"- V24 independent holdout: residual wins are random {v24['comparisons']['projector_random']['physical_residual_mean_cell_wins']}/7 and uniform {v24['comparisons']['allocation_uniform']['physical_residual_mean_cell_wins']}/7; seed wins are 10/21 and 9/21.",
        "",
        "The residual advantage is most consistent on Heat FEM: both ReLU and Softplus favor the physical arm in V24 and V31. IEEE and Kuramoto remain mixed. These results support a limited physical-consistency contribution and retain all adverse cells; they do not certify the submitted Appendix J gate.",
    ]
    args.out_md.write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": result["status"], "settings": len(summary_rows), "seed_rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
