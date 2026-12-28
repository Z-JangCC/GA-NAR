"""Report the prespecified physical-consistency metric matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.build_lrkz_common_grid_v80_table import LABELS, fmt
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def build(root: Path, summary_path: Path, markdown_path: Path,
          csv_path: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    audit_path = root / "audits/lrkz_physical_consistency_v81_verification.json"
    audit = json.loads(audit_path.read_text())
    config_path = root / "configs/lrkz_physical_consistency_v81.json"
    config = json.loads(config_path.read_text())
    common = json.loads((root / config["source_protocol"]).read_text())
    if (summary["status"] != "LRKZ_V81_TEN_SYSTEM_PHYSICAL_CONSISTENCY_COMPLETE" or
            summary["models"] != 180 or
            audit["status"] != "PASS_LRKZ_V81_180_RESIDUAL_TAIL_AND_TANGENT_REPLAYS" or
            audit["source_hashes"]["evaluation"] != sha(summary_path) or
            summary["source_hashes"]["config"] != sha(config_path)):
        raise ValueError("V81 complete independently replayed matrix required")
    by_system = {(row["system"], row["variant"]): row
                 for row in summary["system_summaries"]}
    if len(by_system) != 30:
        raise ValueError("V81 system/arm matrix incomplete")
    lines = ["# LrKz V81: ten-system physical-consistency metrics", "",
             "All metrics use the V80 frozen 180-model common GELU/Softplus grid. "
             "Each system row averages the two activation means; each activation mean "
             "averages three seeds. Lower is better. P95 and worst-decile mean summarize "
             "high-residual test cases. Relative tangent defect measures whether the "
             "model's local input-output change satisfies the linearized governing "
             "equation on 32 fixed test inputs/system and one fixed direction/input. "
             "The same indices/directions are used by P/R/U; no test label selects a model.", ""]
    wins = {}
    for metric, title in (("residual_p95", "95th-percentile physical residual"),
                          ("residual_worst_decile_mean", "Worst-decile mean physical residual"),
                          ("tangent_defect_mean", "Relative tangent-consistency defect")):
        lines.extend([f"## {title}", "",
                      "| System | P | R | U | P gain vs best control |",
                      "|---|---:|---:|---:|---:|"])
        counts = {"R": 0, "U": 0}
        for system in common["systems"]:
            p, r, u = (by_system[(system, variant)][metric]
                       for variant in common["variants"])
            counts["R"] += p < r
            counts["U"] += p < u
            gain = 100 * (min(r, u) - p) / min(r, u)
            lines.append(f"| {LABELS[system]} | {fmt(p)} | {fmt(r)} | {fmt(u)} | {gain:+.2f}% |")
        wins[metric] = counts
        lines.extend(["", f"P wins {counts['R']}/10 systems versus R and "
                      f"{counts['U']}/10 versus U.", ""])
    lines.extend(["## Interpretation", "",
                  "MSE is an auxiliary accuracy measure; lower MSE does not logically "
                  "guarantee a smaller physical residual or tangent defect. "
                  "Improved physical consistency can coexist with modest MSE changes, "
                  "but it does not mathematically require MSE to fluctuate. "
                  "The complete 180-row seed-level CSV retains every arm and setting.", ""])
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    fields = ["system", "activation", "variant", "seed", "mean_residual",
              "residual_p95", "residual_worst_decile_mean",
              "tangent_defect_mean", "tangent_defect_p95", "mse_std",
              "checkpoint_sha256", "tangent_vector_sha256"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({key: row[key] for key in fields})
    report = {"status": "LRKZ_V81_PHYSICAL_CONSISTENCY_TABLE_RENDERED",
              "systems": 10, "models": 180,
              "system_mean_wins": wins,
              "source_hashes": {"config": sha(config_path),
                                "evaluation": sha(summary_path),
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
    report = build(args.root.resolve(), args.summary.resolve(),
                   args.markdown.resolve(), args.csv.resolve())
    print(json.dumps({"status": report["status"],
                      "system_mean_wins": report["system_mean_wins"]}, indent=2))


if __name__ == "__main__":
    main()
