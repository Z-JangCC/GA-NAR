"""Summarize independent NRGD interface efficacy for LrKz Q2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean(rows, key):
    return statistics.mean(float(row[key]) for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    lineage = root / "audits/table1_seed_lineage.csv"
    verification = root / "audits/table1_seed_refit_verification.json"
    rows = list(csv.DictReader(lineage.open(newline="")))
    check = json.loads(verification.read_text())
    if len(rows) != 90 or check["status"] != "PASS_PDF_PRECISION" or check["numeric_cells"] != 90:
        raise ValueError("Table 1 NRGD lineage is incomplete")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["system"], row["input_class"], row["method"])].append(row)
    summaries = []
    for (system, input_class, method), members in sorted(groups.items()):
        summaries.append({"system": system, "input_class": input_class, "method": method,
                          "seeds": len(members),
                          "allocation_mse_mean": mean(members, "allocation_mse"),
                          "capacity_mse_mean": mean(members, "capacity_mse"),
                          "fraction_nmse_mean": mean(members, "fraction_nmse")})
    by_system = {}
    for system in sorted({row["system"] for row in rows}):
        deployable = {row["method"]: row for row in summaries
                      if row["system"] == system and row["input_class"] == "Deployable input"}
        by_system[system] = {
            "nrgd_vs_raw_allocation_ratio": deployable["NRGD"]["allocation_mse_mean"] / deployable["Raw-input control"]["allocation_mse_mean"],
            "nrgd_vs_raw_capacity_ratio": deployable["NRGD"]["capacity_mse_mean"] / deployable["Raw-input control"]["capacity_mse_mean"],
            "nrgd_vs_raw_fraction_ratio": deployable["NRGD"]["fraction_nmse_mean"] / deployable["Raw-input control"]["fraction_nmse_mean"],
            "nrgd_beats_random_allocation": deployable["NRGD"]["allocation_mse_mean"] < deployable["Random-projector control"]["allocation_mse_mean"],
            "nrgd_beats_intensity_allocation": deployable["NRGD"]["allocation_mse_mean"] < deployable["Intensity-only control"]["allocation_mse_mean"],
        }
    result = {
        "status": "LRKZ_Q2_NRGD_INTERFACE_SUMMARY_VERIFIED",
        "systems": len(by_system), "seed_rows": len(rows),
        "pdf_cells_verified": check["numeric_cells"],
        "summaries": summaries, "by_system": by_system,
        "source_hashes": {"seed_lineage": sha(lineage), "verification": sha(verification)},
        "claim_boundary": "This is an independent five-system NRGD interface benchmark. It supports descriptor recoverability under deployable input and privileged geometry settings, but does not certify submitted end-to-end rho/pi supervision or Appendix J.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "systems": result["systems"], "seed_rows": result["seed_rows"]}, indent=2))


if __name__ == "__main__":
    main()
