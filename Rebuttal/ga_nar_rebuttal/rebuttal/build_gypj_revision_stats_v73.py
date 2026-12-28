"""Recompute nine GypJ cells with stronger-baseline Kuramoto FNO evidence."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from rebuttal.build_gypj_revision_stats_v30 import (
    FAMILY_LABELS, LABELS, REPLAY as OLD_REPLAY, SOURCE as OLD_SOURCE,
    effect,
)
from rebuttal.run_e06_joint_operator import ROOT, sha

SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
FAMILIES = ("deeponet", "fno1d", "pinn")
NEW_CELLS = {
    ("ieee118_acpf", "fno1d"),
    ("kuramoto64", "pinn"),
    ("nonlinear_heat_fem", "pinn"),
}
NEW_EVAL = ROOT / "rebuttal_runs/E06_GYPJ_BASELINE_STRENGTH_EVAL_V66"
NEW_AUDIT = {
    system: ROOT / f"audits/gypj_baseline_strength_v66_{'kuramoto' if system == 'kuramoto64' else system}_replay.json"
    for system, _ in sorted(NEW_CELLS)
}
VALIDATION_AUDIT = ROOT / "audits/gypj_baseline_strength_v66_validation.json"
FROZEN_PINN = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_PINN_EVAL_V68/summary.json"
FROZEN_PINN_REPLAY = ROOT / "audits/gypj_kuramoto_pinn_frozen_v68_replay.json"
FROZEN_FNO = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FNO_EVAL_V70/summary.json"
FROZEN_FNO_REPLAY = ROOT / "audits/gypj_ieee_fno_frozen_v70_replay.json"
STRONG_KURAMOTO_FNO = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FNO_EVAL_V72/summary.json"
STRONG_KURAMOTO_FNO_REPLAY = ROOT / "audits/gypj_kuramoto_fno_strength_v72_replay.json"


def source_rows(system, family):
    key = f"{system}:{family}"
    if key == "ieee118_acpf:fno1d":
        data = json.loads(FROZEN_FNO.read_text())
        if (data["status"] != "GYPJ_IEEE_FNO_V70_ALL_ARMS_EVALUATED" or
                len(data["rows"]) != 9):
            raise ValueError("Frozen IEEE FNO nine-arm result differs")
        return FROZEN_FNO, data["rows"]
    if key == "kuramoto64:fno1d":
        data = json.loads(STRONG_KURAMOTO_FNO.read_text())
        if (data["status"] != "GYPJ_KURAMOTO_FNO_V72_ALL_ARMS_EVALUATED" or
                len(data["rows"]) != 9):
            raise ValueError("Stronger Kuramoto FNO nine-arm result differs")
        return STRONG_KURAMOTO_FNO, data["rows"]
    if key == "kuramoto64:pinn":
        data = json.loads(FROZEN_PINN.read_text())
        if (data["status"] != "GYPJ_KURAMOTO_PINN_V68_ALL_ARMS_EVALUATED" or
                len(data["rows"]) != 9):
            raise ValueError("Frozen Kuramoto PINN nine-arm result differs")
        return FROZEN_PINN, data["rows"]
    if (system, family) in NEW_CELLS:
        path = NEW_EVAL / system / "summary.json"
        data = json.loads(path.read_text())
        if (data["status"] != "GYPJ_V66_STRONGER_BASELINE_ALL_ARMS_EVALUATED" or
                data["family"] != family or len(data["rows"]) != 9):
            raise ValueError(f"Incomplete strengthened GypJ cell: {key}")
        return path, data["rows"]
    path = OLD_SOURCE.get(key, OLD_SOURCE[system])
    data = json.loads(path.read_text())
    if key == "kuramoto64:fno1d":
        expected = "GYPJ_V62_KURAMOTO_FNO1D_ALL_ARMS_EVALUATED"
        rows = data["rows"]
    elif key == "nonlinear_heat_fem:deeponet":
        expected = "GYPJ_V65_HEAT_FROZEN_PLUGIN_ALL_ARMS_EVALUATED"
        rows = data["rows"]
    else:
        expected = "GYPJ_V58_NINE_CELL_SYSTEM_EVALUATED"
        rows = [row for row in data["rows"] if row["kind"] == family]
    if data["status"] != expected or len(rows) != 9:
        raise ValueError(f"Incomplete earlier GypJ cell: {key}")
    return path, rows


def build(out_json: Path, out_csv: Path, out_md: Path):
    if any(path.exists() for path in (out_json, out_csv, out_md)):
        raise FileExistsError("GypJ strengthened stats output already exists")
    validation = json.loads(VALIDATION_AUDIT.read_text())
    if (validation["status"] != "GYPJ_V66_VALIDATION_ONLY_BASELINE_STRENGTH_AUDIT" or
            len(validation["groups"]) != 3 or
            not all(group["new_lower_than_old_mean"] for group in validation["groups"])):
        raise ValueError("Validation-only stronger baseline selection differs")
    frozen_replay = json.loads(FROZEN_PINN_REPLAY.read_text())
    if (frozen_replay["status"] != "PASS_GYPJ_KURAMOTO_PINN_FROZEN_V68_ALL_ARM_REPLAY" or
            frozen_replay["jobs"] != 9):
        raise ValueError("Frozen Kuramoto PINN replay differs")
    fno_replay = json.loads(FROZEN_FNO_REPLAY.read_text())
    if (fno_replay["status"] != "PASS_GYPJ_IEEE_FNO_FROZEN_V70_ALL_ARM_REPLAY" or
            fno_replay["jobs"] != 9):
        raise ValueError("Frozen IEEE FNO replay differs")
    kuramoto_fno_replay = json.loads(STRONG_KURAMOTO_FNO_REPLAY.read_text())
    if (kuramoto_fno_replay["status"] != "PASS_GYPJ_KURAMOTO_FNO_STRENGTH_V72_ALL_ARM_REPLAY" or
            kuramoto_fno_replay["jobs"] != 9):
        raise ValueError("Stronger Kuramoto FNO replay differs")
    hashes = {"validation_audit": sha(VALIDATION_AUDIT),
              "frozen_pinn_replay": sha(FROZEN_PINN_REPLAY),
              "frozen_fno_replay": sha(FROZEN_FNO_REPLAY),
              "strong_kuramoto_fno_replay": sha(STRONG_KURAMOTO_FNO_REPLAY)}
    for name, path in OLD_REPLAY.items():
        hashes[f"old_replay:{name}"] = sha(path)
    for system, path in NEW_AUDIT.items():
        audit = json.loads(path.read_text())
        if (audit["status"] != "PASS_GYPJ_V66_STRONGER_BASELINE_ALL_ARM_REPLAY" or
                not audit["new_original_validation_better_than_old"] or
                audit["jobs"] != 9):
            raise ValueError(f"Strengthened GypJ replay differs: {system}")
        hashes[f"new_replay:{system}"] = sha(path)
    summary, seed_rows = [], []
    for system in SYSTEMS:
        for family in FAMILIES:
            source, rows = source_rows(system, family)
            hashes[f"{system}:{family}"] = sha(source)
            paired = {(row["variant"], row["seed"]): row for row in rows}
            if set(paired) != {(variant, seed) for variant in
                              ("original", "physical", "rank_matched_random")
                              for seed in (0, 1, 2)}:
                raise ValueError(f"Incomplete paired seeds: {system}/{family}")
            mse = {variant: statistics.mean(float(paired[(variant, seed)]["mse"])
                                            for seed in (0, 1, 2))
                   for variant in ("original", "physical", "rank_matched_random")}
            residual = {variant: statistics.mean(float(paired[(variant, seed)]["residual"])
                                                 for seed in (0, 1, 2))
                        for variant in ("original", "physical", "rank_matched_random")}
            comparisons = {name: {metric: effect(rows, metric, variant)
                                  for metric in ("mse", "residual")}
                           for name, variant in (("original", "original"),
                                                 ("random", "rank_matched_random"))}
            summary.append({"system": system, "family": family,
                            "source": str(source.relative_to(ROOT)),
                            "strengthened_baseline": (system, family) in NEW_CELLS,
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
        raise ValueError("GypJ strengthened nine-cell matrix incomplete")
    report = {
        "status": "PASS_GYPJ_V73_STRONG_KURAMOTO_FNO_NINE_CELL_PAIRED_EFFECTS",
        "cells": summary, "seed_rows": len(seed_rows),
        "strengthened_cells": [list(cell) for cell in sorted(NEW_CELLS)],
        "pairing_unit": "trained seed within a fixed system/backbone/protocol",
        "n_independent_training_seeds_per_cell": 3,
        "uncertainty": "sample SD of paired seed-level gains; descriptive, not a significance test",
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
    lines = ["# GypJ Nine-Cell Paired Effects With Stronger Kuramoto FNO", "",
             "Kuramoto FNO, Kuramoto PINN and IEEE FNO use validation-strengthened originals frozen in both adapted arms. Physical and rank-matched random modules within each cell share a locked budget and are evaluated together on fresh physical samples. Earlier weaker-backbone and joint-training outcomes remain in the historical record. Other cells retain separately locked protocols; no test outcome selected a candidate within a cell.", "",
             "Paired gains are mean +/- sample SD over three trained seeds. Gains in the reviewer response use the ratio of arm means, a distinct statistic. Raw residual is the mean equation-residual norm divided by the square root of state dimension.", "",
             "| System | Backbone | Original MSE | GA MSE | Random MSE | GA vs Original paired gain | GA vs Random paired gain | MSE wins O/R | Residual means O/GA/R | Residual wins O/R |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        orig, rand = row["comparisons"]["original"], row["comparisons"]["random"]
        mse, residual = row["mse_means"], row["residual_means"]
        family_label = ("FNO-2D" if row["system"] == "nonlinear_heat_fem"
                        and row["family"] == "fno1d" else FAMILY_LABELS[row["family"]])
        lines.append("| {system} | {family} | {o:.6e} | {p:.6e} | {r:.6e} | "
                     "{og:+.3f}% +/- {os:.3f} | {rg:+.3f}% +/- {rs:.3f} | "
                     "{ow}/3, {rw}/3 | {ro:.6e} / {rp:.6e} / {rr:.6e} | "
                     "{orw}/3, {rrw}/3 |".format(
                         system=LABELS[row["system"]], family=family_label,
                         o=mse["original"], p=mse["physical"],
                         r=mse["rank_matched_random"],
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
    lines.extend(["", "The stronger Kuramoto FNO original has lower validation MSE in 3/3 seeds than its earlier short-budget version. Its physical arm improves mean MSE by 0.75% versus original but loses 0.02% versus random; physical residual wins 3/3 versus both. IEEE FNO and Kuramoto PINN still have only 0.20% and 0.08% physical/random mean MSE margins. These results do not show a universal geometry-specific prediction gain. Earlier adverse results remain in the historical evidence matrix. The submitted rank-10 geometry gate is a separate failed necessary criterion.", ""])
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
