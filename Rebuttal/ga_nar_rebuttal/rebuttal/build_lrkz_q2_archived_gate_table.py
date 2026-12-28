"""Summarize archived end-to-end scales, ranks and gate failures for LrKz Q2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
METRICS = ("E_proj", "Q_sub", "Q_int", "Q_alloc", "S_rho", "S_pi")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(release: Path, gate_csv: Path) -> dict:
    with gate_csv.open(newline="") as stream:
        gate_rows = list(csv.DictReader(stream))
    by_key = {(row["system"], row["metric"]): row for row in gate_rows}
    result = []
    for system in SYSTEMS:
        meta_path = release / "data_store/geometry" / system / "geometry.json"
        data = json.loads(meta_path.read_text())
        if (data["GRG_status"] != "UNRESOLVED" or data["status"] != "resolved" or
                float(data["h_rho"]) != .02 or float(data["h_pi"]) != .02):
            raise ValueError(f"archived scale or gate changed: {system}")
        metrics = {name: {"value": float(by_key[(system, name)]["value"]),
                          "pass": by_key[(system, name)]["pass"] == "True"}
                   for name in METRICS}
        result.append({"system": system, "h_rho": float(data["h_rho"]),
                       "h_pi": float(data["h_pi"]), "rank": int(data["rank"]),
                       "scale_selection_status": data["status"],
                       "geometry_resolution_gate": data["GRG_status"],
                       "metrics": metrics, "metadata_sha256": sha(meta_path)})
    return {"status": "LRKZ_Q2_ARCHIVED_END_TO_END_GATE_TABLE_VERIFIED",
            "rows": result, "gate_csv_sha256": sha(gate_csv),
            "claim_boundary": "These are the archived main-run geometry banks. A selected scale does not imply a passed Geometry Resolution Gate; the main 18-grid cannot be called gate-certified."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--gate-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.release.resolve(), args.gate_csv.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
