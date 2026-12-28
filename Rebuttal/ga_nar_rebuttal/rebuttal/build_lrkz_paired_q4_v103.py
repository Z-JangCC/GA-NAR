"""Source-bound paired H7 P/R/exact-U gains and three-seed uncertainty."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


LABELS = {"ieee118_acpf": "IEEE-118",
          "kuramoto64": "Kuramoto",
          "nonlinear_heat_fem": "Heat FEM"}
VARIANTS = ("physics_true", "projector_random", "allocation_uniform_exact")
SEEDS = (0, 1, 2)


def build(root: Path, summary_path: Path, markdown_path: Path,
          csv_path: Path, audit_path: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    verification_path = root / "audits/lrkz_exact_trace_v100_verification.json"
    verified = json.loads(verification_path.read_text())
    training = json.loads((root / "configs/lrkz_exact_trace_training_v99.json").read_text())
    if (summary["status"] != "LRKZ_V100_EXACT_TRACE_FAIR_CONTROL_NEW_HOLDOUT_COMPLETE" or
            summary["models"] != 63 or summary["settings"] != 7 or
            verified["status"] != "PASS_LRKZ_V100_63_EXACT_TRACE_VECTOR_AND_UNIFORM_REPLAY" or
            verified["source_hashes"]["evaluation"] != sha(summary_path) or
            training["variants"] != list(VARIANTS) or
            training["seeds"] != list(SEEDS)):
        raise ValueError("paired Q4 table requires verified V100 matrix")
    raw = {(row["system"], row["activation"], row["variant"], row["seed"]): row
           for row in summary["rows"]}
    if len(raw) != 63:
        raise ValueError("V100 matrix has missing or duplicate model cells")
    seed_rows = []
    group_rows = []
    for system, activations in training["systems"].items():
        for activation in activations:
            groups = {}
            for comparator in VARIANTS[1:]:
                part = []
                for seed in SEEDS:
                    p = raw[(system, activation, "physics_true", seed)]
                    c = raw[(system, activation, comparator, seed)]
                    if (p["labels_sha256"] != c["labels_sha256"] or
                            p["holdout_count"] != c["holdout_count"] or
                            p["stage_b_trainable_parameters"] !=
                            c["stage_b_trainable_parameters"] or
                            c["mse_std"] <= 0 or c["residual_mean"] <= 0):
                        raise ValueError(f"unmatched pair: {system}/{activation}/{seed}")
                    row = {"system": system, "activation": activation,
                           "comparator": comparator, "seed": seed,
                           "mse_gain_pct": (100 * (c["mse_std"] - p["mse_std"]) /
                                            c["mse_std"]),
                           "residual_gain_pct": (100 * (c["residual_mean"] -
                                                       p["residual_mean"]) /
                                                 c["residual_mean"]),
                           "physical_checkpoint_sha256": p["checkpoint_sha256"],
                           "control_checkpoint_sha256": c["checkpoint_sha256"],
                           "labels_sha256": p["labels_sha256"]}
                    seed_rows.append(row)
                    part.append(row)
                groups[comparator] = {
                    metric: {"mean": statistics.mean(row[metric] for row in part),
                             "sample_sd": statistics.stdev(row[metric] for row in part)}
                    for metric in ("mse_gain_pct", "residual_gain_pct")
                }
            group_rows.append({"system": system, "activation": activation,
                               "label": f"{LABELS[system]} / {activation.upper()}",
                               "seed_count": 3, "by_comparator": groups})
    if len(group_rows) != 7 or len(seed_rows) != 42:
        raise ValueError("paired H7 matrix incomplete")
    cols = (("projector_random", "mse_gain_pct"),
            ("allocation_uniform_exact", "mse_gain_pct"),
            ("projector_random", "residual_gain_pct"),
            ("allocation_uniform_exact", "residual_gain_pct"))
    lines = ["# LrKz Q4: paired P versus rank-matched R and exact U", "",
             "Each cell is the mean percentage gain (sample SD in percentage points) "
             "of three seed-paired comparisons, with gain "
             "100(control - P)/control on the same V100 inputs. Positive means P has "
             "lower error. R uses a rank-matched random projector and allocation "
             "recomputed for it; exact U retains physical DRS/rho and fixes "
             "pi=(0.5,0.5). These 7 H7 settings are a new exact-trace training "
             "protocol and must not be pooled with the older 10-system soft-U grid.", "",
             "| Setting | MSE P vs R | MSE P vs exact U | Residual P vs R | Residual P vs exact U |",
             "|---|---:|---:|---:|---:|"]
    for row in group_rows:
        formatted = []
        for comparator, metric in cols:
            stat = row["by_comparator"][comparator][metric]
            formatted.append(f"{stat['mean']:+.2f} ({stat['sample_sd']:.2f})")
        lines.append("| " + row["label"] + " | " + " | ".join(formatted) + " |")
    lines += ["", "The complete 42 paired seed comparisons are in the CSV. "
              "Three seeds support descriptive variability, not a significance claim.", ""]
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(seed_rows[0])
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(seed_rows)
    result = {"status": "PASS_LRKZ_V103_H7_PAIRED_Q4_DESCRIPTIVE_TABLE",
              "settings": 7, "paired_seeds": 42,
              "group_rows": group_rows, "seed_rows": seed_rows,
              "source_hashes": {"evaluation": sha(summary_path),
                                "verification": sha(verification_path),
                                "table": sha(markdown_path),
                                "seed_csv": sha(csv_path),
                                "builder": sha(Path(__file__))}}
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "summary", "markdown", "csv", "audit"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.summary.resolve(),
                   args.markdown.resolve(), args.csv.resolve(), args.audit.resolve())
    print(json.dumps({"status": result["status"],
                      "settings": result["settings"],
                      "paired_seeds": result["paired_seeds"]}, indent=2))


if __name__ == "__main__":
    main()
