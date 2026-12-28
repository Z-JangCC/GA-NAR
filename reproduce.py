"""Recalculate benchmark statistics from the published records using the standard library."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "evidence"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(name, keys, metrics, expected):
    groups = defaultdict(dict)
    for row in read(name):
        group = tuple(row[key] for key in keys.split())
        seed = int(row.get("seed", row.get("router_seed")))
        if seed in groups[group]:
            raise ValueError(f"Duplicate seed in {group}")
        groups[group][seed] = row
    if len(groups) != expected:
        raise ValueError(f"Incomplete {name} matrix")
    result = {}
    for group, rows in groups.items():
        if set(rows) != ({11, 29, 47} if name in ("modular", "factorial") else {0, 1, 2}):
            raise ValueError(f"Unexpected seeds in {group}: {list(rows)}")
        stats = {}
        for metric in metrics.split():
            values = [float(row[metric]) for row in rows.values()]
            if not all(map(math.isfinite, values)):
                raise ValueError(group)
            stats[metric] = dict(mean=statistics.mean(values), sd=statistics.stdev(values))
        result["/".join(group)] = stats
    return result


def compare(stats, method):
    for label, values in stats.items():
        group, arm = label.rsplit("/", 1)
        if arm != method:
            for metric, summary in values.items():
                reference = stats[group + "/" + method][metric]["mean"]
                summary["reduction_by_" + method + "_pct"] = 100 * (1 - reference / summary["mean"])
    return stats


def report():
    activations = summarize("activations", "system activation", "baseline_mse ganar_mse", 18)
    for label, values in activations.items():
        values["mse_reduction_pct"] = 100 * (1 - values["ganar_mse"]["mean"] / values["baseline_mse"]["mean"])
    descriptors = summarize("descriptors", "benchmark input_class method",
                            "allocation_mse capacity_mse fraction_nmse capacity_r2 fraction_mean_correlation", 50)
    return {
        "1,6": descriptors,
        "2": summarize("factorial", "system model condition", "nrmse", 70),
        "3": activations,
        "3_residual_summary": read("residuals"),
        "4,8_settings": read("settings"),
        "5": summarize("oracle", "benchmark", "allocation_mse mode_fraction_mse mode_fraction_normalized_mse", 5),
        "7": summarize("modular", "system model", "nrmse", 25),
        "9,10": summarize("ablation", "system activation method", "mse_std residual_norm_mean", 28),
        "11": compare(summarize("controls", "system activation variant", "mse_std residual_mean", 21), "physics_true"),
        "12,13": compare(summarize("guidance", "system variant", "mse residual", 8), "physical"),
        "14,15": compare(summarize("supervision", "system variant", "mse residual", 8), "physical"),
        "16_diagnostics": read("resolution"),
        "17": compare(summarize("operators", "system family variant", "mse residual", 27), "physical"),
        "figure_15": read("quintiles"),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
