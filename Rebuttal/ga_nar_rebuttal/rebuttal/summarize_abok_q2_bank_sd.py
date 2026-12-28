"""Summarize every prespecified active center bank with seed-level sample SD."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root: Path, output: Path, table: Path) -> dict:
    root, output, table = root.resolve(), output.resolve(), table.resolve()
    source = root / "audits/abok_q2_active_all_systems.json"
    report = json.loads(source.read_text())
    if (report["status"] != "ABOK_Q2_ACTIVE_THREE_SYSTEM_ORIGINAL_BUDGET_SUMMARY" or
            len(report["rows"]) != 27 or not report["all_center_banks_mean_dual_metric_gain"]):
        raise ValueError("Active three-system source is incomplete")
    targets = {
        "ieee118_acpf": "ABOK_Q2_IEEE_MAINSTYLE_TARGETS_V1/ieee118_acpf",
        "kuramoto64": "ABOK_Q2_KURAMOTO_MAINSTYLE_TARGETS_V1/kuramoto64",
        "nonlinear_heat_fem": "ABOK_Q2_HEAT_MAINSTYLE_TARGETS_V1/nonlinear_heat_fem",
    }
    rows = []
    hashes = {"active_all_systems": sha(source), "code": sha(Path(__file__))}
    for system, target_root in targets.items():
        for bank in (101, 202, 303):
            group = [row for row in report["rows"] if row["system"] == system
                     and row["bank_seed"] == bank]
            if sorted(row["train_seed"] for row in group) != [0, 1, 2]:
                raise ValueError(f"Missing bank/seed result: {system}/{bank}")
            manifest_path = root / "rebuttal_runs" / target_root / str(bank) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            if (manifest["bank_seed"] != bank or not manifest["train_only"] or
                    manifest["response_directions_per_center"] != 8 or
                    manifest["allocation_directions_per_center"] != 8 or
                    manifest["hutchinson_probes_per_center"] != 8):
                raise ValueError(f"Original construction budget changed: {system}/{bank}")
            hashes[f"target_manifest/{system}/{bank}"] = sha(manifest_path)
            row = {"system": system, "bank_seed": bank,
                   "center_count": manifest["centers"], "rank": manifest["rank"],
                   "response_directions": 8, "allocation_directions": 8,
                   "hutchinson_probes": 8, "train_seeds": "0;1;2"}
            for field in ("mse_std", "pm_mse_std", "physical_residual_mean",
                          "pm_physical_residual_mean"):
                row[field + "_mean"] = statistics.mean(item[field] for item in group)
                row[field + "_sample_sd"] = statistics.stdev(item[field] for item in group)
            row["mse_gain_pct"] = 100 * (1 - row["mse_std_mean"] / row["pm_mse_std_mean"])
            row["residual_gain_pct"] = 100 * (1 - row["physical_residual_mean_mean"] /
                                                  row["pm_physical_residual_mean_mean"])
            for metric, reference in (("mse", ("mse_std", "pm_mse_std")),
                                      ("residual", ("physical_residual_mean",
                                                    "pm_physical_residual_mean"))):
                gains = [100 * (1 - item[reference[0]] / item[reference[1]])
                         for item in group]
                row[metric + "_paired_gain_mean_pct"] = statistics.mean(gains)
                row[metric + "_paired_gain_sample_sd_pct"] = statistics.stdev(gains)
            rows.append(row)
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "PASS_NINE_ACTIVE_CENTER_BANK_MEAN_AND_SAMPLE_SD",
              "rows": rows, "bank_count": 9, "seed_count_per_bank": 3,
              "all_bank_mean_dual_metric_gains": all(
                  row["mse_gain_pct"] > 0 and row["residual_gain_pct"] > 0 for row in rows),
              "source_sha256": {**hashes, "table": sha(table)},
              "claim_boundary": "Nine predeclared center banks; means and sample SD are across three training seeds within each bank. Banks, not seeds, are independent center-resampling units. Original Appendix J is uncertified."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.out, args.table)
    print(json.dumps({"status": result["status"], "rows": len(result["rows"]),
                      "all_bank_mean_dual_metric_gains": result["all_bank_mean_dual_metric_gains"]}))


if __name__ == "__main__":
    main()
