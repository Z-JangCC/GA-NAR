"""Paired setting-level inference for the complete V71/V72 P/R/U matrices."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def analyze(root: Path, output: Path) -> dict:
    sources = {
        "V71": root / "rebuttal_runs/LRKZ_CALIBRATED_EVAL_V71/summary.json",
        "V72": root / "rebuttal_runs/LRKZ_VALIDATION_CALIBRATED_EVAL_V72/summary.json",
    }
    result = {"status": "LRKZ_V71_V72_COMPLETE_SETTING_PAIRED_INFERENCE",
              "unit": "seven system/activation settings; three seeds nested within each setting",
              "versions": {}, "source_hashes": {}}
    for version, path in sources.items():
        data = json.loads(path.read_text())
        if data["models"] != 63 or data["settings"] != 7 or data["paired_rows"] != 42:
            raise ValueError(f"{version} matrix incomplete")
        lookup = {(row["system"], row["activation"], row["variant"]): row
                  for row in data["summaries"]}
        analyses = {}
        for metric in ("residual_mean", "mse_mean"):
            for comparator in ("projector_random", "allocation_uniform"):
                effects = []
                for system, activation in sorted({(row["system"], row["activation"])
                                                  for row in data["summaries"]}):
                    p = lookup[(system, activation, "physics_true")][metric]
                    c = lookup[(system, activation, comparator)][metric]
                    effects.append({"system": system, "activation": activation,
                                    "physical": p, "control": c,
                                    "control_over_physical": c / p,
                                    "log_control_over_physical": math.log(c / p)})
                values = np.asarray([row["log_control_over_physical"] for row in effects])
                rng = np.random.default_rng(2026117100 + (1 if version == "V72" else 0) +
                                            (10 if metric == "mse_mean" else 0) +
                                            (100 if comparator == "allocation_uniform" else 0))
                bootstrap = values[rng.integers(0, len(values), (20000, len(values)))].mean(axis=1)
                signs = np.asarray(list(itertools.product((-1., 1.), repeat=len(values))))
                null = (signs * values).mean(axis=1)
                observed = float(values.mean())
                analyses[f"{metric}/{comparator}"] = {
                    "setting_effects": effects,
                    "setting_mean_wins": int(np.sum(values > 0)),
                    "geometric_mean_control_over_physical": math.exp(observed),
                    "bootstrap_95pct_geometric_ratio": [float(math.exp(v)) for v in
                                                        np.quantile(bootstrap, [.025, .975])],
                    "exact_one_sided_sign_flip_p": float(np.mean(null >= observed - 1e-15)),
                    "bootstrap_resampling_unit": "setting",
                }
        result["versions"][version] = analyses
        result["source_hashes"][version] = sha(path)
    result["source_hashes"]["code"] = sha(Path(__file__))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root.resolve(), args.out.resolve())
    print(json.dumps({version: {key: {label: value[label] for label in
                                    ("setting_mean_wins", "geometric_mean_control_over_physical",
                                     "bootstrap_95pct_geometric_ratio", "exact_one_sided_sign_flip_p")}
                                for key, value in result["versions"][version].items()}
                      for version in result["versions"]}, indent=2))


if __name__ == "__main__":
    main()
