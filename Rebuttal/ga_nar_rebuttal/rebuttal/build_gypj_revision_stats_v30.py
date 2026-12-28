"""Recompute paired GypJ effects from frozen per-seed evaluation records."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, sha

SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
FAMILIES = ("deeponet", "fno1d", "pinn")
SOURCE = {
    system: ROOT / "rebuttal_runs/E06_GYPJ_NINE_CELL_EVAL_V58" / system / "summary.json"
    for system in SYSTEMS
}
SOURCE["kuramoto64:fno1d"] = (
    ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FNO1D_EVAL_V62/summary.json"
)
SOURCE["nonlinear_heat_fem:deeponet"] = (
    ROOT / "rebuttal_runs/E06_GYPJ_HEAT_DEEPONET_EVAL_V65/summary.json"
)
REPLAY = {
    "nine_cell": ROOT / "audits/gypj_nine_cell_v58_replay.json",
    "kuramoto_fno": ROOT / "audits/gypj_kuramoto_fno1d_v62_replay.json",
    "heat_deeponet": ROOT / "audits/gypj_heat_deeponet_v65_replay.json",
}
LABELS = {
    "ieee118_acpf": "IEEE-118",
    "kuramoto64": "Kuramoto-64",
    "nonlinear_heat_fem": "Heat FEM",
}
FAMILY_LABELS = {"deeponet": "DeepONet", "fno1d": "FNO-1D", "pinn": "PINN"}


def read_source(system: str, family: str):
    key = f"{system}:{family}"
    path = SOURCE.get(key, SOURCE[system])
    payload = json.loads(path.read_text())
    if key == "kuramoto64:fno1d":
        expected = "GYPJ_V62_KURAMOTO_FNO1D_ALL_ARMS_EVALUATED"
        rows = payload["rows"]
    elif key == "nonlinear_heat_fem:deeponet":
        expected = "GYPJ_V65_HEAT_FROZEN_PLUGIN_ALL_ARMS_EVALUATED"
        rows = payload["rows"]
    else:
        expected = "GYPJ_V58_NINE_CELL_SYSTEM_EVALUATED"
        rows = [row for row in payload["rows"] if row["kind"] == family]
    if payload["status"] != expected or len(rows) != 9 or payload.get("holdout_used_for_selection"):
        raise ValueError(f"Incomplete or selected GypJ source: {key}")
    seen = {(row["variant"], row["seed"]) for row in rows}
    if seen != {(variant, seed) for variant in ("original", "physical", "rank_matched_random")
                for seed in (0, 1, 2)}:
        raise ValueError(f"Incomplete three-arm seeds: {key}")
    return path, rows


def effect(rows, field: str, comparator: str):
    paired = {(row["variant"], row["seed"]): row for row in rows}
    values = []
    for seed in (0, 1, 2):
        base = float(paired[(comparator, seed)][field])
        enhanced = float(paired[("physical", seed)][field])
        if base <= 0:
            raise ValueError("Comparator metric must be positive")
        values.append(100 * (base - enhanced) / base)
    base_mean = statistics.mean(float(paired[(comparator, seed)][field]) for seed in (0, 1, 2))
    enhanced_mean = statistics.mean(float(paired[("physical", seed)][field]) for seed in (0, 1, 2))
    return {
        "paired_gain_pct_by_seed": values,
        "paired_gain_mean_pct": statistics.mean(values),
        "paired_gain_sample_sd_pct": statistics.stdev(values),
        "physical_paired_wins": sum(value > 0 for value in values),
        "gain_of_arm_means_pct": 100 * (base_mean - enhanced_mean) / base_mean,
    }


def build(out_json: Path, out_csv: Path, out_md: Path):
    if any(path.exists() for path in (out_json, out_csv, out_md)):
        raise FileExistsError("GypJ revision stats output already exists")
    replays = {name: json.loads(path.read_text()) for name, path in REPLAY.items()}
    if (replays["nine_cell"]["status"] != "PASS_GYPJ_V58_NINE_CELL_ALL_ARM_REPLAY" or
            replays["nine_cell"]["jobs"] != 81 or
            replays["kuramoto_fno"]["status"] != "PASS_GYPJ_V62_KURAMOTO_FNO1D_ALL_ARM_REPLAY" or
            replays["heat_deeponet"]["status"] != "PASS_GYPJ_V65_HEAT_DEEPONET_ALL_ARM_REPLAY"):
        raise ValueError("GypJ independent replay chain incomplete")
    summary = []
    seed_rows = []
    hashes = {f"replay:{name}": sha(path) for name, path in REPLAY.items()}
    for system in SYSTEMS:
        for family in FAMILIES:
            source, rows = read_source(system, family)
            hashes[f"{system}:{family}"] = sha(source)
            paired = {(row["variant"], row["seed"]): row for row in rows}
            mse = {variant: statistics.mean(float(paired[(variant, seed)]["mse"])
                                            for seed in (0, 1, 2))
                   for variant in ("original", "physical", "rank_matched_random")}
            residual = {variant: statistics.mean(float(paired[(variant, seed)]["residual"])
                                                 for seed in (0, 1, 2))
                        for variant in ("original", "physical", "rank_matched_random")}
            comparisons = {
                name: {metric: effect(rows, metric, comparator)
                       for metric in ("mse", "residual")}
                for name, comparator in (("original", "original"),
                                         ("random", "rank_matched_random"))
            }
            summary.append({"system": system, "family": family,
                            "source": str(source.relative_to(ROOT)),
                            "mse_means": mse, "residual_means": residual,
                            "comparisons": comparisons})
            for seed in (0, 1, 2):
                for variant in ("original", "physical", "rank_matched_random"):
                    row = paired[(variant, seed)]
                    seed_rows.append({"system": system, "family": family,
                                      "seed": seed, "variant": variant,
                                      "mse": row["mse"], "residual": row["residual"],
                                      "checkpoint_sha256": row["checkpoint_sha256"]})
    if len(summary) != 9 or len(seed_rows) != 81:
        raise ValueError("GypJ revision matrix incomplete")
    report = {
        "status": "PASS_GYPJ_REVISION_NINE_CELL_PAIRED_EFFECTS",
        "cells": summary, "seed_rows": len(seed_rows),
        "pairing_unit": "trained seed within a fixed system/backbone/protocol",
        "n_independent_training_seeds_per_cell": 3,
        "uncertainty": "sample SD of three paired seed-level relative gains; descriptive only",
        "source_hashes": hashes,
        "builder_sha256": sha(Path(__file__)),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)
    lines = ["# GypJ Paired Effects and Residuals", "",
             "Each row pairs three trained seeds within one system and backbone. ",
             "The table reports the mean and sample SD of *seed-level* MSE gain; ",
             "these differ slightly from gains computed from arm means. ",
             "With three seeds, the SD and win count are descriptive, not significance tests. ",
             "Raw residual is the mean equation-residual norm divided by the square root of state dimension; ",
             "lower is better. Complete per-seed values are in the companion CSV.", "",
             "| System | Backbone | GA vs Original MSE gain, mean +/- SD | GA vs Random MSE gain, mean +/- SD | MSE wins O/R | Residual means O/GA/R | Residual wins O/R |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary:
        orig = row["comparisons"]["original"]
        rand = row["comparisons"]["random"]
        residual = row["residual_means"]
        lines.append("| {system} | {family} | {og:+.3f}% +/- {os:.3f} | "
                     "{rg:+.3f}% +/- {rs:.3f} | {ow}/3, {rw}/3 | "
                     "{ro:.6e} / {rp:.6e} / {rr:.6e} | {orw}/3, {rrw}/3 |".format(
                         system=LABELS[row["system"]],
                         family=("FNO-2D" if row["system"] == "nonlinear_heat_fem"
                                 and row["family"] == "fno1d" else FAMILY_LABELS[row["family"]]),
                         og=orig["mse"]["paired_gain_mean_pct"],
                         os=orig["mse"]["paired_gain_sample_sd_pct"],
                         rg=rand["mse"]["paired_gain_mean_pct"],
                         rs=rand["mse"]["paired_gain_sample_sd_pct"],
                         ow=orig["mse"]["physical_paired_wins"],
                         rw=rand["mse"]["physical_paired_wins"],
                         ro=residual["original"], rp=residual["physical"],
                         rr=residual["rank_matched_random"],
                         orw=orig["residual"]["physical_paired_wins"],
                         rrw=rand["residual"]["physical_paired_wins"]))
    lines.extend(["", "The full physical allocation mechanism and the submitted rank-10 geometry gate are separate claims. Results from revised protocols are not pooled as independent replications.", ""])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.json.resolve(), args.csv.resolve(), args.markdown.resolve())
    print(json.dumps({"status": result["status"], "cells": len(result["cells"]),
                      "seed_rows": result["seed_rows"]}, indent=2))


if __name__ == "__main__":
    main()
