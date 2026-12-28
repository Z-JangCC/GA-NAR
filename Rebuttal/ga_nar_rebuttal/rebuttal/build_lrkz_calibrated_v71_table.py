"""Render the complete seven-setting V71 matched-control matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def build(root: Path, summary_path: Path, markdown_path: Path, csv_path: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    valid_statuses = {"LRKZ_V71_THREE_ARM_NEW_HOLDOUT_COMPLETE",
                      "LRKZ_V72_VALIDATION_CALIBRATED_NEW_HOLDOUT_COMPLETE"}
    if (summary["status"] not in valid_statuses or
            summary["models"] != 63 or summary["settings"] != 7 or
            summary["paired_rows"] != 42 or summary["model_selection_used_holdout"]):
        raise ValueError("V71 complete frozen evaluation required")
    config = json.loads((root / "configs/lrkz_calibrated_full_v70.json").read_text())
    lookup = {(row["system"], row["activation"], row["variant"]): row
              for row in summary["summaries"]}
    version = "V72" if summary["validation_calibration_applied"] else "V71"
    lines = [f"# LrKz {version}: full matched calibrated GANR matrix", "",
             "Fresh physical holdout: 1,000 inputs/system; three paired seeds/setting. "
             "All three arms have the same revised architecture, parameter count, "
             "training budget, and train-only geometry access. Lower is better. "
             "P = physical projector/targets; R = rank-matched random projector "
             "with allocation recomputed for it; U = physical projector with "
             "uniform allocation supervision.", "",
             "## Physical residual", "",
             "| System | Activation | P mean +/- SD | R mean +/- SD | U mean +/- SD | P<R | P<U |",
             "|---|---|---:|---:|---:|:---:|:---:|"]
    comparisons = {}
    for metric in ("residual_mean", "mse_mean"):
        if metric == "mse_mean":
            lines.extend(["", "## Standardized prediction MSE", "",
                          "| System | Activation | P mean +/- SD | R mean +/- SD | U mean +/- SD | P<R | P<U |",
                          "|---|---|---:|---:|---:|:---:|:---:|"])
        sd_key = "residual_sample_sd" if metric == "residual_mean" else "mse_sample_sd"
        wins = {"projector_random": 0, "allocation_uniform": 0}
        for system, activations in config["systems"].items():
            for activation in activations:
                scores = {variant: lookup[(system, activation, variant)]
                          for variant in config["variants"]}
                physical = scores["physics_true"]
                entries = [f"{scores[variant][metric]:.6g} +/- {scores[variant][sd_key]:.2g}"
                           for variant in config["variants"]]
                flags = []
                for variant in config["variants"][1:]:
                    better = physical[metric] < scores[variant][metric]
                    wins[variant] += int(better)
                    flags.append("yes" if better else "no")
                lines.append(f"| {system} | {activation} | " + " | ".join(entries + flags) + " |")
        comparisons[metric] = wins
        lines.extend(["", f"Setting-mean P wins: vs R {wins['projector_random']}/7; "
                      f"vs U {wins['allocation_uniform']}/7."])
    lines.extend(["", "## Interpretation boundary", "",
                  "This is a prospective follow-up using a revised branch-balanced, "
                  "learned-temperature architecture. It does not retroactively "
                  "change the submitted architecture or certify the original Appendix J bank. "
                  "The table includes every setting and both requested controls; "
                  "the seed-level matrix is in the companion CSV.", ""])
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["system", "activation", "variant", "seed",
                                                       "mse_std", "residual_mean",
                                                       "validation_mse", "validation_residual",
                                                       "learned_temperature", "checkpoint_sha256"])
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    result = {"status": f"LRKZ_{version}_FULL_MATRIX_RENDERED",
              "settings": 7, "models": 63,
              "setting_mean_wins": comparisons,
              "source_hashes": {"summary": sha(summary_path),
                                "markdown": sha(markdown_path), "csv": sha(csv_path),
                                "code": sha(Path(__file__))}}
    markdown_path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "summary", "markdown", "csv"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.summary.resolve(),
                   args.markdown.resolve(), args.csv.resolve())
    print(json.dumps(result["setting_mean_wins"], indent=2))


if __name__ == "__main__":
    main()
