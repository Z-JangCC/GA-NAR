"""Source-bound 2x2 projector/allocation effects on the fresh V107 holdout."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


ARMS = ("physics_true", "allocation_uniform_exact",
        "projector_random", "random_uniform_exact")
LABELS = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto",
          "nonlinear_heat_fem": "Heat FEM"}


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values)}


def build(root: Path, summary_path: Path, markdown_path: Path,
          csv_path: Path, audit_path: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    verified_path = root / "audits/lrkz_factorial_v107_verification.json"
    verified = json.loads(verified_path.read_text())
    training = json.loads((root / "configs/lrkz_exact_trace_training_v99.json").read_text())
    if (summary["status"] != "LRKZ_V107_FOUR_ARM_FACTORIAL_NEW_HOLDOUT_COMPLETE" or
            summary["models"] != 84 or summary["settings"] != 7 or
            verified["status"] != "PASS_LRKZ_V107_84_FACTORIAL_VECTOR_AND_UNIFORM_REPLAY" or
            verified["source_hashes"]["evaluation"] != sha(summary_path)):
        raise ValueError("verified complete V107 factorial matrix required")
    raw = {(row["system"], row["activation"], row["variant"], row["seed"]): row
           for row in summary["rows"]}
    if len(raw) != 84:
        raise ValueError("duplicate or missing factorial model cell")
    groups, paired = [], []
    for system, activations in training["systems"].items():
        for activation in activations:
            part = []
            for seed in training["seeds"]:
                cells = {arm: raw[(system, activation, arm, seed)] for arm in ARMS}
                if (len({cell["labels_sha256"] for cell in cells.values()}) != 1 or
                        len({cell["stage_b_trainable_parameters"] for cell in cells.values()}) != 1 or
                        any(cell["mse_std"] <= 0 or cell["residual_mean"] <= 0
                            for cell in cells.values())):
                    raise ValueError(f"factorial pair not matched: {system}/{activation}/{seed}")
                row = {"system": system, "activation": activation, "seed": seed,
                       "labels_sha256": cells[ARMS[0]]["labels_sha256"]}
                for metric in ("mse_std", "residual_mean"):
                    p, u, r, ru = (cells[arm][metric] for arm in ARMS)
                    row.update({f"{metric}_{arm}": cells[arm][metric] for arm in ARMS})
                    row[f"{metric}_allocation_given_physical_raw"] = u - p
                    row[f"{metric}_orientation_given_uniform_raw"] = ru - u
                    row[f"{metric}_allocation_given_random_raw"] = ru - r
                    row[f"{metric}_interaction_raw"] = (u - p) - (ru - r)
                    row[f"{metric}_allocation_given_physical_gain_pct"] = 100 * (u - p) / u
                    row[f"{metric}_orientation_given_uniform_gain_pct"] = 100 * (ru - u) / ru
                    row[f"{metric}_allocation_given_random_gain_pct"] = 100 * (ru - r) / ru
                paired.append(row)
                part.append(row)
            statistics_by_metric = {}
            for metric in ("mse_std", "residual_mean"):
                statistics_by_metric[metric] = {
                    "arms": {arm: mean_sd([row[f"{metric}_{arm}"] for row in part])
                             for arm in ARMS},
                    "allocation_given_physical_gain_pct": mean_sd([
                        row[f"{metric}_allocation_given_physical_gain_pct"]
                        for row in part]),
                    "orientation_given_uniform_gain_pct": mean_sd([
                        row[f"{metric}_orientation_given_uniform_gain_pct"]
                        for row in part]),
                    "allocation_given_random_gain_pct": mean_sd([
                        row[f"{metric}_allocation_given_random_gain_pct"]
                        for row in part]),
                    "interaction_raw": mean_sd([
                        row[f"{metric}_interaction_raw"] for row in part]),
                }
            groups.append({"system": system, "activation": activation,
                           "label": f"{LABELS[system]} / {activation}",
                           "seed_count": 3, "metrics": statistics_by_metric})
    if len(groups) != 7 or len(paired) != 21:
        raise ValueError("factorial H7 pairs incomplete")
    lines = ["# LrKz: 2x2 physical/random projector by physical/uniform allocation", "",
             "P-P is physical projector/physical allocation; P-U is physical projector/"
             "exact uniform; R-R is the same-rank random projector with its own "
             "recomputed physical-response allocation; R-U combines that random "
             "projector with exact uniform. All four share the same GANR graph, "
             "physical intensity target, paired seeds, training budgets and the "
             "fresh V107 inputs. The mean values are over three seeds; lower is better.", "",
             "For each metric, allocation|P = E(P-U)-E(P-P), orientation|U = "
             "E(R-U)-E(P-U), and interaction = allocation|P - "
             "[E(R-U)-E(R-R)]. Positive first two raw contrasts favor physical "
             "information. Percentage gains normalize by the respective control "
             "error and are displayed as mean% (sample SD in percentage points). "
             "Three seeds support descriptive comparisons, not significance claims.", ""]
    for metric, title in (("residual_mean", "Raw equation residual"),
                          ("mse_std", "Standardized prediction MSE")):
        lines += [f"## {title}", "",
                  "| H7 setting | P-P | P-U | R-R | R-U | Allocation given P gain | Orientation given uniform gain |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for group in groups:
            values = group["metrics"][metric]
            arm_means = [values["arms"][arm]["mean"] for arm in ARMS]
            alloc = values["allocation_given_physical_gain_pct"]
            orient = values["orientation_given_uniform_gain_pct"]
            lines.append("| " + group["label"] + " | " +
                         " | ".join(f"{value:.4e}" for value in arm_means) +
                         f" | {alloc['mean']:+.2f} ({alloc['sample_sd']:.2f})" +
                         f" | {orient['mean']:+.2f} ({orient['sample_sd']:.2f}) |")
        lines.append("")
    lines += ["All 21 seed-paired four-arm rows, including raw factorial "
              "interactions and unfavorable cells, are in the CSV.", ""]
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    fields = list(paired[0])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired)
    result = {"status": "PASS_LRKZ_V107_FOUR_ARM_FACTORIAL_TABLE",
              "settings": 7, "paired_seeds": 21,
              "groups": groups, "seed_rows": paired,
              "source_hashes": {"evaluation": sha(summary_path),
                                "verification": sha(verified_path),
                                "markdown": sha(markdown_path),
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
