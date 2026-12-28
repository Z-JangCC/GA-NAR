"""Combine original-budget geometry versus label controls across three systems."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, output: Path, table: Path) -> dict:
    root, output, table = root.resolve(), output.resolve(), table.resolve()
    prior_path = root / "audits/abok_q3_wall_near_capacity.json"
    cost_path = root / "audits/abok_q3_base_label_cost.json"
    kuramoto_path = root / "audits/abok_q3_kuramoto_equal_wall_verification.json"
    pilot_path = root / "audits/abok_q3_kuramoto_cost_pilot.json"
    prior = json.loads(prior_path.read_text())
    base_cost = json.loads(cost_path.read_text())
    kuramoto = json.loads(kuramoto_path.read_text())
    pilot = json.loads(pilot_path.read_text())
    if (prior["status"] != "PASS_SIX_WALL_NEAR_CAPACITY_REPLAYS_EXPLORATORY" or
            len(prior["by_system"]) != 2 or
            kuramoto["status"] != "PASS_KURAMOTO_EQUAL_WALL_SIX_CHECKPOINT_REPLAYS_EXPLORATORY" or
            len(kuramoto["pairs"]) != 3 or
            pilot["status"] != "PASS_KURAMOTO_ORIGINAL_BUDGET_COST_PILOT" or
            not pilot["center_match_archived"] or
            pilot["projector_max_abs_gap_archived"] > 1e-6 or
            prior["test_used_for_selection"] or kuramoto["test_used_for_selection"]):
        raise ValueError("Three-system original-budget Q3 evidence incomplete")
    base = {row["system"]: row for row in base_cost["rows"]}
    rows = []
    for member in prior["by_system"]:
        system = member["system"]
        source = base[system]
        rows.append({"system": system,
                     "geometry_centers": 1024 if system == "ieee118_acpf" else 512,
                     "response_directions_per_center": 8,
                     "allocation_directions_per_center": 8,
                     "hutchinson_probes_per_center": 8,
                     "geometry_construction_sec": member["geometry_construction_sec"],
                     "base_training_labels": source["base_training_labels"],
                     "base_label_generation_sec": source["fresh_base_label_generation_sec"],
                     "extra_label_count": member["extra_label_count"],
                     "extra_label_generation_sec": member["label_generation_sec"],
                     "geometry_mse_mean": member["geometry_mse_mean"],
                     "labels_mse_mean": member["capacity_mse_mean"],
                     "geometry_residual_mean": member["geometry_residual_mean"],
                     "labels_residual_mean": member["capacity_residual_mean"],
                     "geometry_stage_sec": member["geometry_plus_training_sec"],
                     "labels_stage_sec": member["label_plus_training_sec"],
                     "archived_pm_training_mean_sec": source["archived_pm_training_mean_sec"],
                     "geometry_epoch_cap": 200, "labels_epoch_cap": 200,
                     "label_generation_method": ("continuation solver" if system == "ieee118_acpf"
                                                 else "nonlinear solver"),
                     "cost_protocol_note": "IEEE geometry uses a compatible 180-output proxy" if system == "ieee118_acpf" else "Original 512-center Heat build"})
    pm_metrics = [(root.parent.parent / "GA_NAR_LW_LATEST_REPRO_RELEASE/ganar_lw_independent/"
                   "results/kuramoto64/pm_relu" / str(seed) / "metrics.json")
                  for seed in (0, 1, 2)]
    pm_mean = sum(json.loads(path.read_text())["wall_time"] for path in pm_metrics) / 3
    rows.append({"system": "kuramoto64", "geometry_centers": 512,
                 "response_directions_per_center": 8,
                 "allocation_directions_per_center": 8,
                 "hutchinson_probes_per_center": 8,
                 "geometry_construction_sec": kuramoto["geometry_construction_wall_sec"],
                 "base_training_labels": pilot["label_count"],
                 "base_label_generation_sec": pilot["label_generation_wall_sec"],
                 "extra_label_count": 3650000,
                 "extra_label_generation_sec": kuramoto["labels_generation_wall_sec"],
                 "geometry_mse_mean": kuramoto["geometry_mse_mean"],
                 "labels_mse_mean": kuramoto["labels_mse_mean"],
                 "geometry_residual_mean": kuramoto["geometry_residual_mean"],
                 "labels_residual_mean": kuramoto["labels_residual_mean"],
                 "geometry_stage_sec": kuramoto["geometry_plus_training_sec"],
                 "labels_stage_sec": kuramoto["labels_plus_training_sec"],
                 "archived_pm_training_mean_sec": pm_mean,
                 "geometry_epoch_cap": 200, "labels_epoch_cap": 1,
                 "label_generation_method": "exact inverse construction",
                 "cost_protocol_note": "Kuramoto label arm uses one full data pass; optimization steps differ"})
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_THREE_SYSTEM_ORIGINAL_BUDGET_COST_AND_OUTCOMES",
              "rows": rows,
              "source_sha256": {"prior": sha(prior_path), "base_cost": sha(cost_path),
                                "kuramoto": sha(kuramoto_path), "kuramoto_pilot": sha(pilot_path),
                                "pm_metrics": {str(path): sha(path) for path in pm_metrics},
                                "table": sha(table), "code": sha(Path(__file__))},
              "claim_boundary": "IEEE/Heat are near equal construction-wall capacity comparisons with the same 200-epoch cap. Kuramoto independently matches geometry and direct inverse label-generation wall time but uses one complete large-label pass against a 200-epoch geometry cap; its residual outcome favors extra labels. No universal dominance or strict equal-operation claim."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.out, args.table)
    print(json.dumps({"status": report["status"], "systems": [row["system"] for row in report["rows"]]}, indent=2))


if __name__ == "__main__":
    main()
