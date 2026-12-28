"""Summarize every LrKz revised-control cell from independently replayed runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")
VARIANTS = ("physics_true", "projector_random", "allocation_uniform")
SOURCES = {
    "Heat FEM V52": (
        "rebuttal_runs/LRKZ_HEAT_REVISED_EVAL_V52/summary.json",
        "audits/lrkz_heat_revised_v52_holdout_verification.json",
        "PASS_LRKZ_V52_HEAT_RANK3_54_CHECKPOINT_VECTOR_REPLAY",
    ),
    "Kuramoto V60 (fixed epoch)": (
        "rebuttal_runs/LRKZ_KURAMOTO_FIXED_EPOCH_EVAL_V60/summary.json",
        "audits/lrkz_kuramoto_fixed_epoch_v60_verification.json",
        "PASS_LRKZ_V60_FIXED_EPOCH_54_CHECKPOINT_VECTOR_REPLAY",
    ),
    "IEEE-118 V58": (
        "rebuttal_runs/LRKZ_IEEE_STRONGER_EVAL_V58/summary.json",
        "audits/lrkz_ieee_stronger_v58_holdout_verification.json",
        "PASS_LRKZ_V58_IEEE_STRONGER_54_CHECKPOINT_VECTOR_REPLAY",
    ),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(root: Path) -> dict:
    systems = []
    source_hashes = {}
    for name, (relative, audit_relative, expected_status) in SOURCES.items():
        path, audit_path = root / relative, root / audit_relative
        report, audit = (json.loads(p.read_text()) for p in (path, audit_path))
        if (audit["status"] != expected_status or audit["models"] != 54 or
                audit["source_hashes"]["evaluation"] != sha(path) or
                report["models"] != 54 or len(report["rows"]) != 54 or
                len(report["paired"]) != 36 or len(report["summaries"]) != 18 or
                report["model_selection_used_holdout"] or
                report["original_appendix_j_certified"]):
            raise ValueError(f"Incomplete or changed verified matrix: {name}")
        rows = {(row["activation"], row["variant"], row["seed"]): row
                for row in report["rows"]}
        if (len(rows) != 54 or
                set(rows) != {(a, v, s) for a in ACTIVATIONS for v in VARIANTS
                             for s in (0, 1, 2)}):
            raise ValueError(f"Missing or duplicate arm/seed row: {name}")
        pairs = {(row["activation"], row["comparator"], row["seed"]): row
                 for row in report["paired"]}
        if (len(pairs) != 36 or
                set(pairs) != {(a, v, s) for a in ACTIVATIONS for v in VARIANTS[1:]
                               for s in (0, 1, 2)}):
            raise ValueError(f"Missing or duplicate paired row: {name}")
        arms = {}
        for variant in VARIANTS:
            part = [row for row in report["rows"] if row["variant"] == variant]
            arms[variant] = {
                "residual_mean_equal_activation_weight": sum(
                    row["residual_mean"] for row in part) / 18,
                "mse_mean_equal_activation_weight": sum(row["mse_std"] for row in part) / 18,
            }
        comparisons = {}
        for variant in VARIANTS[1:]:
            part = [pairs[(a, variant, s)] for a in ACTIVATIONS for s in (0, 1, 2)]
            for row in part:
                physical = rows[(row["activation"], "physics_true", row["seed"])]
                control = rows[(row["activation"], variant, row["seed"])]
                if (abs(row["control_minus_physical_residual"] -
                        (control["residual_mean"] - physical["residual_mean"])) > 1e-10 or
                        abs(row["control_minus_physical_mse"] -
                            (control["mse_std"] - physical["mse_std"])) > 1e-10):
                    raise ValueError(f"Paired metric mismatch: {name}/{variant}")
            control_mean = arms[variant]["residual_mean_equal_activation_weight"]
            physical_mean = arms["physics_true"]["residual_mean_equal_activation_weight"]
            comparisons[variant] = {
                "relative_residual_reduction_pct_equal_activation_weight":
                    100 * (control_mean - physical_mean) / control_mean,
                "physical_residual_mean_cell_wins": sum(
                    sum(pairs[(a, variant, s)]["control_minus_physical_residual"]
                        for s in (0, 1, 2)) > 0 for a in ACTIVATIONS),
                "physical_residual_seed_wins": sum(
                    row["control_minus_physical_residual"] > 0 for row in part),
                "physical_mse_mean_cell_wins": sum(
                    sum(pairs[(a, variant, s)]["control_minus_physical_mse"]
                        for s in (0, 1, 2)) > 0 for a in ACTIVATIONS),
                "physical_mse_seed_wins": sum(
                    row["control_minus_physical_mse"] > 0 for row in part),
            }
        systems.append({"system": name, "models": 54, "cells": 6, "seeds": 3,
                        "arms": arms, "comparisons": comparisons})
        source_hashes[name] = {"evaluation": sha(path), "verification": sha(audit_path)}
    original_mse_path = root / "audits/lrkz_original_main_performance_audit.json"
    original_residual_path = root / "audits/lrkz_legacy_residual_18.json"
    selection_path = root / "audits/lrkz_q3_selection_exact.json"
    full18_path = root / "outputs/result_tables/lrkz_full18_v33.json"
    coverage_path = root / "audits/coverage_e07.csv"
    original_mse, original_residual, selection, full18 = (
        json.loads(p.read_text()) for p in
        (original_mse_path, original_residual_path, selection_path, full18_path))
    if (original_mse["status"] != "PASS_LRKZ_ORIGINAL_LEGACY_18_CELL_MSE_SUPERIORITY" or
            original_residual["status"] != "PASS_LRKZ_LEGACY_MAIN_STRICT_RESIDUAL_18_CELL_AUDIT" or
            selection["status"] != "EXACT_DESCRIPTIVE_SELECTION_AUDIT_LEGACY_PROTOCOLS" or
            len(original_mse["cells"]) != 18 or original_residual["cells"] != 18 or
            original_residual["seed_pairs"] != 54 or
            full18["status"] != "LRKZ_FULL18_V33_COMPLETE_RESIDUAL_FIRST_DESCRIPTIVE_TABLE" or
            len(full18["cells"]) != 18):
        raise ValueError("Original or selection audit changed")
    selected = {(row["system"], row["activation"])
                for row in full18["cells"] if row["selected_in_legacy_h7"]}
    with coverage_path.open(newline="") as stream:
        coverage = list(csv.DictReader(stream))
    coverage_rows = {(row["system"], row["activation"]): row for row in coverage}
    if (len(selected) != 7 or len(coverage) != 18 or len(coverage_rows) != 18 or
            sha(coverage_path) != selection["source_sha256"] or
            set(coverage_rows) != {(row["system"], row["activation"])
                                   for row in original_mse["cells"]} or
            selected != {key for key, row in coverage_rows.items()
                         if row["selected_h7"] == "True"}):
        raise ValueError("Legacy full-18 selection or metrics do not align")
    strata = []
    for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        groups = {}
        for label, chosen in (("selected", True), ("unselected", False)):
            keys = [key for key in coverage_rows if key[0] == system and
                    (key in selected) == chosen]
            groups[label] = {
                "count": len(keys),
                "activations": sorted(key[1] for key in keys),
                "mse_reduction_pct": sum(
                    100 * float(coverage_rows[key]["main_paired_mse_reduction_mean"])
                    for key in keys) / len(keys),
                "corrected_residual_reduction_pct": sum(
                    100 * float(coverage_rows[key]["main_replayed_residual_reduction_mean"])
                    for key in keys) / len(keys),
            }
        if groups["selected"]["count"] != selection["selected_system_counts"][system]:
            raise ValueError(f"Legacy H7 selected count changed: {system}")
        strata.append({"system": system, "groups": groups})
    for label, count, source_key in (("selected", 7, "selected_mean"),
                                     ("unselected", 11, "unselected_mean")):
        for metric, source_metric in (("mse_reduction_pct", "mse_reduction"),
                                      ("corrected_residual_reduction_pct",
                                       "corrected_residual_reduction")):
            weighted = sum(row["groups"][label]["count"] *
                           row["groups"][label][metric] for row in strata) / count
            if abs(weighted - 100 * selection["metrics"][source_metric][source_key]) > 1e-10:
                raise ValueError(f"H7 stratified {label}/{metric} does not replay")
    return {
        "status": "LRKZ_V62_COMPLETE_EVIDENCE_SYNTHESIS_AUTHOR_REVIEW",
        "systems": systems,
        "legacy_main": {"mse_mean_cell_wins": sum(
                            row["ganar_mse"] < row["baseline_mse"]
                            for row in original_mse["cells"]),
                        "mse_seed_wins": sum(
                            row["paired_mse_win_count"] for row in original_mse["cells"]),
                        "strict_residual_mean_cell_wins": original_residual["mean_residual_wins"],
                        "strict_residual_seed_wins": original_residual["seed_residual_wins"]},
        "h7_selection": {
            "selected_count": selection["selected_count"],
            "unselected_count": selection["unselected_count"],
            "selected_mse_reduction_pct": 100 * selection["metrics"]["mse_reduction"]["selected_mean"],
            "unselected_mse_reduction_pct": 100 * selection["metrics"]["mse_reduction"]["unselected_mean"],
            "selected_corrected_residual_reduction_pct": 100 * selection["metrics"]["corrected_residual_reduction"]["selected_mean"],
            "unselected_corrected_residual_reduction_pct": 100 * selection["metrics"]["corrected_residual_reduction"]["unselected_mean"],
        },
        "h7_selection_by_system": strata,
        "source_hashes": source_hashes | {
            "legacy_mse": sha(original_mse_path),
            "legacy_residual": sha(original_residual_path),
            "h7_selection": sha(selection_path),
            "full18_selection": sha(full18_path),
            "coverage_csv": sha(coverage_path),
            "builder": sha(Path(__file__)),
        },
        "claim_boundary": (
            "Descriptive equal-activation weighting within each independent revised protocol. "
            "Do not pool systems or interpret legacy checkpoint performance as proof of "
            "the proposed layer-wise method. Original Appendix J is not certified."
        ),
    }


def render_markdown(result: dict) -> str:
    lines = [
        "# LrKz V62: complete evidence synthesis",
        "",
        "All revised-control cells are included. Residual reduction is computed "
        "from the six activation means within each system, with each activation "
        "weighted equally: 100 * (control - physical) / control. Negative values "
        "mean the control has the lower residual. These are descriptive, separate "
        "protocols and are not pooled into a significance claim.",
        "",
        "| System | Comparator | Residual reduction | Residual cell wins | "
        "Residual seed wins | MSE cell wins | MSE seed wins |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"projector_random": "Rank-matched random",
              "allocation_uniform": "Uniform allocation"}
    for system in result["systems"]:
        for comparator, row in system["comparisons"].items():
            lines.append(
                f"| {system['system']} | {labels[comparator]} | "
                f"{row['relative_residual_reduction_pct_equal_activation_weight']:+.2f}% | "
                f"{row['physical_residual_mean_cell_wins']}/6 | "
                f"{row['physical_residual_seed_wins']}/18 | "
                f"{row['physical_mse_mean_cell_wins']}/6 | "
                f"{row['physical_mse_seed_wins']}/18 |")
    legacy = result["legacy_main"]
    selection = result["h7_selection"]
    lines += [
        "", "## Submitted-result replay and Appendix H coverage", "",
        f"- Legacy main standardized MSE: {legacy['mse_mean_cell_wins']}/18 "
        f"cell means and {legacy['mse_seed_wins']}/54 seeds favor Full; strict "
        f"physical residual: {legacy['strict_residual_mean_cell_wins']}/18 "
        f"means and {legacy['strict_residual_seed_wins']}/54 seeds favor Full.",
        f"- Appendix H selected seven: MSE reduction "
        f"{selection['selected_mse_reduction_pct']:.2f}% versus "
        f"{selection['unselected_mse_reduction_pct']:.2f}% for the other eleven; "
        f"corrected residual reduction "
        f"{selection['selected_corrected_residual_reduction_pct']:.2f}% versus "
        f"{selection['unselected_corrected_residual_reduction_pct']:.2f}%.",
        "", "Per-system means below use the same paired-seed reduction "
        "definition as the global Q3 audit.",
        "", "| System | H7 / other n | MSE gain H7 / other | "
        "Residual gain H7 / other |",
        "|---|---:|---:|---:|",
    ]
    names = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto-64",
             "nonlinear_heat_fem": "Heat FEM"}
    for row in result["h7_selection_by_system"]:
        chosen, other = row["groups"]["selected"], row["groups"]["unselected"]
        lines.append(
            f"| {names[row['system']]} | {chosen['count']} / {other['count']} | "
            f"{chosen['mse_reduction_pct']:.3f}% / {other['mse_reduction_pct']:.3f}% | "
            f"{chosen['corrected_residual_reduction_pct']:.3f}% / "
            f"{other['corrected_residual_reduction_pct']:.3f}% |")
    lines += [
        "", "The legacy Full checkpoints do not exercise the proposed layer-wise "
        "modulation path. The independently revised numeric gates and active "
        "controls cannot retroactively certify the original Appendix J bank.",
        "", "Source paths and SHA-256 hashes are in the companion JSON.", "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    markdown_path = args.out.with_suffix(".md")
    markdown_path.write_text(render_markdown(result))
    result["markdown_sha256"] = sha(markdown_path)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "systems": len(result["systems"])},
                     indent=2))


if __name__ == "__main__":
    main()
