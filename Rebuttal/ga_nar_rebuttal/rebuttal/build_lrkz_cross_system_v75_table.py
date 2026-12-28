"""Render the complete four-system P/R/U matrix and paired effects."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_cross_system_data_v74 import sha


def build(root: Path, summary_path: Path, markdown_path: Path,
          csv_path: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    config = json.loads((root / "configs/lrkz_cross_system_extension_v74.json").read_text())
    if (summary["status"] != "LRKZ_V75_FOUR_SYSTEM_THREE_ARM_FRESH_HOLDOUT_COMPLETE" or
            summary["models"] != 72 or summary["settings"] != 8 or
            summary["paired_rows"] != 48 or summary["model_selection_used_holdout"]):
        raise ValueError("V75 full matrix missing")
    lookup = {(row["system"], row["activation"], row["variant"]): row
              for row in summary["summaries"]}
    lines = ["# LrKz V75: four-system physical-origin extension", "",
             "Prospective 4 systems x 2 activations x 3 arms x 3 paired seeds. "
             "Each system has 512 fresh solver-labeled inputs. P uses train-only "
             "physical projector and allocation; R uses a rank-matched random "
             "projector with physical allocation recomputed for that projector; "
             "U retains the physical projector and intensity target with uniform "
             "allocation supervision. All arms have equal architecture, capacity, "
             "training budget, and selection rule. Lower is better.", ""]
    effects = {}
    for metric, label, sd_key in (("residual_mean", "Physical residual / sqrt(state dimension)",
                                   "residual_sample_sd"),
                                  ("mse_mean", "Standardized prediction MSE", "mse_sample_sd")):
        lines.extend([f"## {label}", "",
                      "| System | Activation | P mean +/- SD | R mean +/- SD | U mean +/- SD | P<R | P<U |",
                      "|---|---|---:|---:|---:|:---:|:---:|"])
        comparisons = {variant: [] for variant in config["variants"][1:]}
        for system in config["systems"]:
            for activation in config["activations"]:
                rows = {variant: lookup[(system, activation, variant)]
                        for variant in config["variants"]}
                p = rows["physics_true"][metric]
                entries = [f"{rows[variant][metric]:.7g} +/- {rows[variant][sd_key]:.2g}"
                           for variant in config["variants"]]
                flags = []
                for variant in config["variants"][1:]:
                    comparisons[variant].append(math.log(rows[variant][metric] / p))
                    flags.append("yes" if p < rows[variant][metric] else "no")
                lines.append(f"| {system} | {activation} | " + " | ".join(entries + flags) + " |")
        lines.append("")
        for variant, values in comparisons.items():
            values = np.asarray(values)
            observed = float(values.mean())
            null = np.asarray(list(itertools.product((-1., 1.), repeat=len(values))))
            p_value = float(np.mean((null * values).mean(axis=1) >= observed - 1e-15))
            key = f"{metric}/{variant}"
            effects[key] = {"setting_wins": int(np.sum(values > 0)),
                            "settings": len(values),
                            "geometric_mean_control_over_physical": math.exp(observed),
                            "exact_one_sided_setting_sign_flip_p": p_value}
            label = "R" if variant == "projector_random" else "U"
            lines.append(f"P vs {label}: {effects[key]['setting_wins']}/{len(values)} setting means; "
                         f"geometric {label}/P={math.exp(observed):.4f}; "
                         f"exact one-sided setting sign-flip p={p_value:.4f}.")
        lines.append("")
    lines.extend(["This is a new-system extension. It does not retroactively "
                  "change the submitted Table 3 or Appendix H results. "
                  "The complete seed-level matrix is in the companion CSV.", ""])
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["system", "activation", "variant", "seed", "residual_mean",
                  "mse_std", "validation_residual", "validation_mse",
                  "checkpoint_sha256"]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({key: row[key] for key in fieldnames})
    result = {"status": "LRKZ_V75_FULL_FOUR_SYSTEM_MATRIX_RENDERED",
              "systems": 4, "settings": 8, "models": 72,
              "paired_effects": effects,
              "source_hashes": {"evaluation": sha(summary_path),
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
    print(json.dumps(result["paired_effects"], indent=2))


if __name__ == "__main__":
    main()
