"""Export stable, reviewer-readable per-seed GypJ results from the audited ledger."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, sha

SOURCE = ROOT / "outputs/result_tables/gypj_revision_seed_rows_v73.csv"
STATS = ROOT / "audits/gypj_revision_stats_v73.json"
SYSTEMS = {
    "ieee118_acpf": "IEEE-118",
    "kuramoto64": "Kuramoto-64",
    "nonlinear_heat_fem": "Heat FEM",
}
FAMILIES = {"deeponet": "DeepONet", "fno1d": "FNO-1D", "pinn": "PINN"}
ARMS = {
    "original": "Original",
    "physical": "+GA-NAR module",
    "rank_matched_random": "Matched random",
}
FIELDS = (
    "system", "backbone", "seed", "arm",
    "standardized_state_mse", "raw_equation_residual",
    "checkpoint_sha256",
)


def export(out_csv: Path, out_audit: Path):
    if out_csv.exists() or out_audit.exists():
        raise FileExistsError("GypJ per-seed export already exists")
    stats = json.loads(STATS.read_text())
    if (stats["status"] !=
            "PASS_GYPJ_V73_STRONG_KURAMOTO_FNO_NINE_CELL_PAIRED_EFFECTS" or
            stats["seed_rows"] != 81 or len(stats["cells"]) != 9):
        raise ValueError("GypJ source statistics differ")
    with SOURCE.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [
            "system", "family", "seed", "variant", "mse", "residual",
            "checkpoint_sha256",
        ]:
            raise ValueError("GypJ source CSV schema differs")
        source_rows = list(reader)
    if len(source_rows) != 81:
        raise ValueError("GypJ source CSV has incomplete seed-arm rows")
    expected_keys = {
        (system, family, seed, arm)
        for system in SYSTEMS
        for family in FAMILIES
        for seed in range(3)
        for arm in ARMS
    }
    keys = {
        (row["system"], row["family"], int(row["seed"]), row["variant"])
        for row in source_rows
    }
    if keys != expected_keys:
        raise ValueError("GypJ seed-arm coverage or uniqueness differs")
    indexed = {(row["system"], row["family"], int(row["seed"]),
                row["variant"]): row for row in source_rows}
    if len(indexed) != 81:
        raise ValueError("Duplicate GypJ seed-arm row")
    expected = {(row["system"], row["family"]): row for row in stats["cells"]}
    for system in SYSTEMS:
        for family in FAMILIES:
            cell = expected[(system, family)]
            for variant in ARMS:
                selected = [indexed[(system, family, seed, variant)]
                            for seed in range(3)]
                for source_field, mean_field in (
                    ("mse", "mse_means"), ("residual", "residual_means")
                ):
                    mean = statistics.mean(float(row[source_field])
                                           for row in selected)
                    if not math.isclose(
                        mean, cell[mean_field][variant], rel_tol=1e-12
                    ):
                        raise ValueError(
                            f"GypJ per-seed mean differs: "
                            f"{system}/{family}/{variant}/{source_field}"
                        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in source_rows:
            system, family = row["system"], row["family"]
            mse, residual = float(row["mse"]), float(row["residual"])
            checksum = row["checkpoint_sha256"]
            if (not math.isfinite(mse) or not math.isfinite(residual) or
                    mse <= 0 or residual <= 0 or
                    re.fullmatch(r"[0-9a-f]{64}", checksum) is None):
                raise ValueError("Invalid GypJ per-seed metric or checkpoint hash")
            label = ("FNO-2D" if system == "nonlinear_heat_fem" and
                     family == "fno1d" else FAMILIES[family])
            writer.writerow({
                "system": SYSTEMS[system],
                "backbone": label,
                "seed": row["seed"],
                "arm": ARMS[row["variant"]],
                "standardized_state_mse": row["mse"],
                "raw_equation_residual": row["residual"],
                "checkpoint_sha256": checksum,
            })
    report = {
        "status": "PASS_GYPJ_REBUTTAL_PER_SEED_EXPORT",
        "rows": 81,
        "system_backbone_cells": 9,
        "seeds_per_cell": 3,
        "arms_per_seed": 3,
        "means_match_audited_statistics": True,
        "source_hashes": {
            "ledger": sha(SOURCE),
            "statistics": sha(STATS),
            "exporter": sha(Path(__file__)),
            "export": sha(out_csv),
        },
    }
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.csv.resolve(), args.audit.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "rows", "system_backbone_cells")}, indent=2))


if __name__ == "__main__":
    main()
