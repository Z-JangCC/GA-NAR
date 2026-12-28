"""Bootstrap paired effects for same-backbone GypJ holdouts.

The bootstrap resamples holdout rows within each fixed seed. It does not
replace the prespecified three-seed paired result; it reports uncertainty for
the descriptive per-seed effects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays


def percentile_interval(values, rng, samples=20000):
    values = np.asarray(values, dtype=np.float64)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def paired_effects(evaluation: Path, baseline_variant: str, variants: tuple[str, ...],
                   output: Path, label: str):
    summary = json.loads((evaluation / "summary.json").read_text())
    if summary.get("test_or_holdout_used_for_selection", True) is not False:
        raise ValueError("holdout selection flag is not false")
    raw, _, _, _, _, _, _, _ = system_arrays("ieee118_acpf")
    labels_path = (ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_GRID_HOLDOUT_V7/labels.npz"
                   if "GRID" in str(evaluation) else
                   ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_HOLDOUT_V5/labels.npz")
    with np.load(labels_path, allow_pickle=False) as labels:
        target = (labels["z"][:, raw["retained_output_indices"].astype(int)] - raw["z_mean"]) / raw["z_scale"]
    rng = np.random.default_rng(2026110971)
    rows = []
    for variant in variants:
        per_seed = []
        for seed in (0, 1, 2):
            base = np.load(evaluation / baseline_variant / str(seed) / "vectors.npz")
            current = np.load(evaluation / variant / str(seed) / "vectors.npz")
            base_mse = np.mean((base["prediction_std"] - target) ** 2, axis=1)
            current_mse = np.mean((current["prediction_std"] - target) ** 2, axis=1)
            mse_delta = current_mse - base_mse
            residual_delta = current["residual_per_sample"] - base["residual_per_sample"]
            per_seed.append({"seed": seed,
                             "mse_delta_mean": float(mse_delta.mean()),
                             "mse_delta_bootstrap_95ci": percentile_interval(mse_delta, rng),
                             "mse_sample_win_fraction": float(np.mean(mse_delta < 0)),
                             "residual_delta_mean": float(residual_delta.mean()),
                             "residual_delta_bootstrap_95ci": percentile_interval(residual_delta, rng),
                             "residual_sample_win_fraction": float(np.mean(residual_delta < 0))})
        mean_mse = float(np.mean([row["mse_delta_mean"] for row in per_seed]))
        mean_res = float(np.mean([row["residual_delta_mean"] for row in per_seed]))
        rows.append({"variant": variant, "baseline": baseline_variant,
                     "mse_delta_mean_across_seeds": mean_mse,
                     "residual_delta_mean_across_seeds": mean_res,
                     "mse_seed_wins": sum(row["mse_delta_mean"] < 0 for row in per_seed),
                     "residual_seed_wins": sum(row["residual_delta_mean"] < 0 for row in per_seed),
                     "per_seed": per_seed})
    report = {"status": "PASS_GYPJ_PAIRED_EFFECT_BOOTSTRAP",
              "label": label, "baseline": baseline_variant,
              "variants": list(variants), "holdout_count": len(target),
              "bootstrap_samples": 20000, "rows": rows,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"evaluation": sha(evaluation / "summary.json"),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = paired_effects(args.evaluation.resolve(), args.baseline,
                            tuple(args.variants), args.out.resolve(), args.label)
    print(json.dumps({"status": report["status"], "label": report["label"],
                      "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
