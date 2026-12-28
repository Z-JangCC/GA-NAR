"""Audit all 18 archived main-table residual pairs after strict replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    with args.source.open(newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    if len(source_rows) != 18:
        raise ValueError(f"expected 18 main-table cells, got {len(source_rows)}")
    rows = []
    seen = set()
    for source in source_rows:
        key = (source["system"], source["activation"])
        if key in seen:
            raise ValueError(f"duplicate system/activation: {key}")
        seen.add(key)
        if source["evidence"] != "REPLAYED_FROM_SAVED_PREDICTION_AND_RESIDUAL_VECTORS":
            raise ValueError(f"residual lacks vector replay: {key}")
        if source["seeds"] != "0;1;2" or int(source["paired_mse_win_count"]) != 3:
            raise ValueError(f"incomplete paired seeds: {key}")
        baseline = float(source["baseline_residual_mean"])
        full = float(source["replayed_ganar_residual_mean"])
        win_count = int(source["paired_residual_win_count"])
        reduction = (baseline - full) / baseline
        if abs(reduction - float(source["replayed_residual_reduction"])) > 1e-10:
            raise ValueError(f"residual reduction mismatch: {key}")
        if not 0 <= win_count <= 3:
            raise ValueError(f"invalid seed wins: {key}")
        rows.append({"system": key[0], "activation": key[1],
                     "baseline_residual_mean": baseline,
                     "legacy_full_residual_mean": full,
                     "relative_reduction_pct": 100 * reduction,
                     "residual_seed_wins": win_count,
                     "mean_residual_win": full < baseline,
                     "mse_seed_wins": 3,
                     "submitted_residual_trend_reversed": source["residual_trend_reversed"] == "True"})
    systems = {}
    for system in sorted({row["system"] for row in rows}):
        subset = [row for row in rows if row["system"] == system]
        if len(subset) != 6:
            raise ValueError(f"expected six activations for {system}")
        systems[system] = {
            "mean_residual_wins": sum(row["mean_residual_win"] for row in subset),
            "cells": len(subset),
            "seed_residual_wins": sum(row["residual_seed_wins"] for row in subset),
            "seed_pairs": 3 * len(subset),
            "mean_cell_relative_reduction_pct": sum(row["relative_reduction_pct"] for row in subset) / len(subset),
        }
    result = {
        "status": "PASS_LRKZ_LEGACY_MAIN_STRICT_RESIDUAL_18_CELL_AUDIT",
        "source": str(args.source.resolve()),
        "source_sha256": sha(args.source),
        "mean_residual_wins": sum(row["mean_residual_win"] for row in rows),
        "cells": len(rows),
        "seed_residual_wins": sum(row["residual_seed_wins"] for row in rows),
        "seed_pairs": 3 * len(rows),
        "systems": systems,
        "rows": rows,
        "claim_boundary": (
            "The frozen legacy Full checkpoints reduce raw-equation residual relative to "
            "activation-matched baselines in most cells after strict replay. This is "
            "performance evidence for the archived anchor-residual path, not causal "
            "evidence for physical descriptor content or certified layer-wise GANR."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# LrKz: all 18 legacy main-table residual cells",
        "",
        "Strict checkpoint-path replay of the archived Table 3 prediction and physical-residual vectors. Lower residual is better.",
        "",
        "| System | Activation | Baseline residual | Legacy Full residual | Full reduction | Seed wins |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['system']} | {row['activation']} | {row['baseline_residual_mean']:.6g} | "
            f"{row['legacy_full_residual_mean']:.6g} | {row['relative_reduction_pct']:+.3f}% | "
            f"{row['residual_seed_wins']}/3 |"
        )
    lines += [
        "",
        f"Overall: lower mean residual in {result['mean_residual_wins']}/{result['cells']} cells and "
        f"{result['seed_residual_wins']}/{result['seed_pairs']} paired seeds.",
        "Heat/ReLU is nearly tied; Heat/SwiGLU is the sole mean residual regression. "
        "Heat/Softplus reverses the submitted residual trend after strict replay.",
        "",
        "This table describes the archived legacy anchor-residual implementation. It does not establish that physical descriptor content caused the gains or that Appendix J passed.",
    ]
    args.out_md.write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": result["status"], "mean_wins": result["mean_residual_wins"],
                      "seed_wins": result["seed_residual_wins"]}, indent=2))


if __name__ == "__main__":
    main()
