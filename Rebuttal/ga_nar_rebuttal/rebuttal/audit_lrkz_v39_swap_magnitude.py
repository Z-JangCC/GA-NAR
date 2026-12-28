"""Post hoc pi-swap amplitude and per-unit sensitivity audit for V39."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path) -> dict:
    evaluation_path = root / "rebuttal_runs/LRKZ_IEEE_MATCHED_EVAL_V39/summary.json"
    verification_path = root / "audits/lrkz_ieee_matched_shuffle_v39_verification.json"
    evaluation, verification = (json.loads(path.read_text()) for path in
                                (evaluation_path, verification_path))
    if (evaluation["status"] != "LRKZ_V39_MATCHED_ARM_DESCRIPTOR_SHUFFLE_EVALUATED" or
            evaluation["models"] != 54 or
            verification["status"] != "PASS_LRKZ_V39_54_MATCHED_ARM_SHUFFLE_VECTOR_REPLAY" or
            verification["models"] != 54 or
            verification["source_hashes"]["evaluation_summary"] != sha(evaluation_path)):
        raise ValueError("V39 full vector replay must pass before amplitude audit")
    eval_root = evaluation_path.parent
    rows = []
    for source in evaluation["rows"]:
        path = (eval_root / source["activation"] / source["variant"] /
                str(source["seed"]) / "interventions.npz")
        if source["vectors_sha256"] != sha(path):
            raise ValueError(f"V39 vector archive changed: {path}")
        with np.load(path, allow_pickle=False) as saved:
            pi, permutation = saved["pi_predicted"], saved["permutation"]
        swap_rms = float(np.sqrt(np.mean((pi[permutation] - pi) ** 2)))
        if swap_rms <= 0:
            raise ValueError("V39 pi shuffle has zero amplitude")
        penalty = source["values"]["pi_shuffled"]["residual_penalty_pct"]
        rows.append({"activation": source["activation"], "variant": source["variant"],
                     "seed": source["seed"], "pi_swap_rms": swap_rms,
                     "residual_penalty_pct": penalty,
                     "residual_penalty_per_pi_rms": penalty / swap_rms,
                     "vectors_sha256": sha(path)})
    if len(rows) != 54:
        raise ValueError("V39 amplitude audit missing model rows")
    lookup = {(row["activation"], row["variant"], row["seed"]): row for row in rows}
    by_variant = {}
    for variant in VARIANTS:
        part = [row for row in rows if row["variant"] == variant]
        by_variant[variant] = {
            "models": len(part),
            "pi_swap_rms_mean": statistics.mean(row["pi_swap_rms"] for row in part),
            "residual_penalty_pct_mean": statistics.mean(row["residual_penalty_pct"] for row in part),
            "residual_penalty_per_pi_rms_mean": statistics.mean(
                row["residual_penalty_per_pi_rms"] for row in part),
        }
    interactions = {}
    for variant in ("projector_random", "allocation_uniform"):
        part = []
        for activation in ACTIVATIONS:
            for seed in (0, 1, 2):
                physical = lookup[(activation, "physics_true", seed)]
                control = lookup[(activation, variant, seed)]
                part.append({"activation": activation, "seed": seed,
                             "physical_minus_control_per_unit": (
                                 physical["residual_penalty_per_pi_rms"] -
                                 control["residual_penalty_per_pi_rms"])})
        interactions[variant] = {
            "physical_per_unit_seed_wins": sum(row["physical_minus_control_per_unit"] > 0 for row in part),
            "physical_per_unit_mean_cell_wins": sum(statistics.mean(
                row["physical_minus_control_per_unit"] for row in part
                if row["activation"] == activation) > 0 for activation in ACTIVATIONS),
            "mean_difference": statistics.mean(row["physical_minus_control_per_unit"] for row in part),
            "seed_pairs": len(part), "cells": len(ACTIVATIONS),
        }
    return {
        "status": "LRKZ_V39_POSTHOC_SWAP_MAGNITUDE_AUDIT",
        "models": len(rows), "rows": rows,
        "by_variant": by_variant, "per_unit_interactions": interactions,
        "posthoc_not_preregistered": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"evaluation": sha(evaluation_path),
                          "verification": sha(verification_path),
                          "code": sha(Path(__file__))},
        "interpretation": "Physical pi varies more across inputs than random-projector pi. Larger raw shuffle penalty is evidence for stronger physical allocation signal, but per-unit perturbation sensitivity does not favor physical over random. Post hoc normalization is a diagnostic, not a replacement for preregistered V39 effects."
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# LrKz V39: post hoc pi-swap magnitude diagnostic",
        "",
        "The preregistered V39 endpoint is the raw relative residual penalty after a fixed pi derangement. This follow-up divides that penalty by each frozen model's pi-swap RMS to check whether the physical arm is more sensitive per unit perturbation.",
        "",
        "| Arm | Models | Mean pi-swap RMS | Mean residual penalty | Mean penalty / RMS |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        row = result["by_variant"][variant]
        lines.append(f"| {variant} | {row['models']} | {row['pi_swap_rms_mean']:.6g} | "
                     f"{row['residual_penalty_pct_mean']:+.3f}% | "
                     f"{row['residual_penalty_per_pi_rms_mean']:+.3f} |")
    lines += ["", "| Comparator | Physical per-unit seed wins | Physical per-unit activation wins | Mean difference |",
              "|---|---:|---:|---:|"]
    for variant in ("projector_random", "allocation_uniform"):
        row = result["per_unit_interactions"][variant]
        lines.append(f"| {variant} | {row['physical_per_unit_seed_wins']}/18 | "
                     f"{row['physical_per_unit_mean_cell_wins']}/6 | "
                     f"{row['mean_difference']:+.3f} |")
    lines += ["", "The physical arm's larger unnormalized pi-shuffle penalty is accompanied by a larger pi perturbation. This analysis is post hoc and cannot establish higher physical sensitivity at equal perturbation amplitude. The complete 54-model matched-arm V39 table remains the primary result."]
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": result["status"],
                      "by_variant": result["by_variant"],
                      "per_unit_interactions": result["per_unit_interactions"]}, indent=2))


if __name__ == "__main__":
    main()
