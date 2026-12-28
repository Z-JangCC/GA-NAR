"""Describe Appendix H's seven-setting coverage without pooling protocols."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


SELECTED = {
    ("ieee118_acpf", "relu"), ("ieee118_acpf", "gelu"),
    ("ieee118_acpf", "swiglu"), ("kuramoto64", "relu"),
    ("kuramoto64", "gelu"), ("nonlinear_heat_fem", "relu"),
    ("nonlinear_heat_fem", "softplus"),
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-seeds", type=Path, required=True)
    parser.add_argument("--replayed", type=Path, required=True)
    parser.add_argument("--h7-seeds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main = read_csv(args.main_seeds)
    replay = read_csv(args.replayed)
    h7 = read_csv(args.h7_seeds)
    main_groups = defaultdict(list)
    for row in main:
        main_groups[(row["system"], row["activation"])].append(row)
    replayed = {(r["system"], r["activation"], r["variant"], int(r["seed"])): r
                for r in replay}
    h7_groups = defaultdict(dict)
    for row in h7:
        h7_groups[(row["system"], row["activation"], int(row["seed"]))][row["method"]] = row
    if len(main_groups) != 18 or len(h7_groups) != 21:
        raise ValueError("unexpected main or H7 setting coverage")
    rows = []
    for key, source in sorted(main_groups.items()):
        system, activation = key
        seeds = sorted(int(row["seed"]) for row in source)
        if seeds != [0, 1, 2]:
            raise ValueError(f"main seed mismatch: {key}")
        source = sorted(source, key=lambda row: int(row["seed"]))
        mse_improvements = [(float(row["baseline_mse"]) - float(row["ganar_mse"])) /
                            float(row["baseline_mse"]) for row in source]
        residual_improvements = []
        for seed in seeds:
            base = replayed[(system, activation, "legacy_baseline", seed)]
            ganr = replayed[(system, activation, "legacy_ganar", seed)]
            residual_improvements.append(
                (float(base["replayed_residual_norm_mean"]) -
                 float(ganr["replayed_residual_norm_mean"])) /
                float(base["replayed_residual_norm_mean"])
            )
        mse_mean, mse_sd = mean_sd(mse_improvements)
        res_mean, res_sd = mean_sd(residual_improvements)
        rows.append({"system": system, "activation": activation,
                     "selected_h7": key in SELECTED, "seeds": "0;1;2",
                     "main_paired_mse_reduction_mean": mse_mean,
                     "main_paired_mse_reduction_sample_sd": mse_sd,
                     "main_mse_seed_wins": sum(value > 0 for value in mse_improvements),
                     "main_replayed_residual_reduction_mean": res_mean,
                     "main_replayed_residual_reduction_sample_sd": res_sd,
                     "main_residual_seed_wins": sum(value > 0 for value in residual_improvements)})
    if sum(row["selected_h7"] for row in rows) != 7:
        raise ValueError("H7 selected setting list changed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name, subset in (("h7_selected", [r for r in rows if r["selected_h7"]]),
                         ("h7_unselected", [r for r in rows if not r["selected_h7"]])):
        values = [r["main_paired_mse_reduction_mean"] for r in subset]
        summary[name] = {"settings": len(subset), "mse_reduction_median": statistics.median(values),
                         "mse_reduction_mean": statistics.mean(values),
                         "mse_reduction_min": min(values), "mse_reduction_max": max(values),
                         "residual_three_seed_win_settings": sum(r["main_residual_seed_wins"] == 3
                                                               for r in subset)}
    controls = {}
    for method in ("Capacity Control", "Generic Geometry Control"):
        wins = 0
        for system, activation in sorted(SELECTED):
            full = [float(h7_groups[(system, activation, seed)]["Full GA-NAR"]["mse_std"])
                    for seed in (0, 1, 2)]
            other = [float(h7_groups[(system, activation, seed)][method]["mse_std"])
                     for seed in (0, 1, 2)]
            wins += statistics.mean(full) < statistics.mean(other)
        controls[method] = {"h7_mean_mse_wins_for_full": wins, "total_settings": 7,
                            "protocol": "LEGACY_H7_ANCHOR_ONLY"}
    summary["h7_control_comparison"] = controls
    summary["warning"] = ("Main selected/unselected statistics describe coverage only. "
                          "H7 controls are compared only within the H7 protocol.")
    summary_path = args.out.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
