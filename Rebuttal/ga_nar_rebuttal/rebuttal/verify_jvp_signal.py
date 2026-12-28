"""Verify archived-bank JVP signal vectors, hashes, and cost counts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rebuttal.audit_jvp_signal import SYSTEMS, sha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    audit = args.audit_root.resolve()
    rows = []
    artifacts = {}
    workspace = Path(__file__).resolve().parents[3]
    for system in SYSTEMS:
        path = audit / system
        status_path = path / "status.json"
        ratio_path = path / "signal_ratios.csv"
        report = json.loads(status_path.read_text())
        vector_path = path / "jvp_energy.npz"
        if report["status"] != "RETROSPECTIVE_COMPLETE" or report["vectors_sha256"] != sha(vector_path):
            raise ValueError(f"incomplete or changed JVP audit: {system}")
        with np.load(vector_path, allow_pickle=False) as vectors:
            energy = vectors["jvp_energy"]
            residual = vectors["residual_rms"]
            indices = vectors["center_index"]
        n = report["centers_total"]
        if (len(energy) != n or len(residual) != n or
                not np.array_equal(indices, np.arange(n)) or
                not np.isfinite(energy).all() or np.any(energy <= 0) or
                not np.isfinite(residual).all()):
            raise ValueError(f"invalid JVP vector contents: {system}")
        if report["jvp_factorizations"] != n or \
           report["linear_rhs_actions"] != n * report["hutchinson_directions_per_center"]:
            raise ValueError(f"inconsistent JVP cost counts: {system}")
        checks = {
            "source_dataset_sha256": source / "data_store/processed" / system / "dataset.npz",
            "source_geometry_sha256": source / "data_store/geometry" / system / "geometry.npz",
            "source_geometry_meta_sha256": source / "data_store/geometry" / system / "geometry.json",
        }
        for field, original in checks.items():
            if report[field] != sha(original):
                raise ValueError(f"source asset hash changed: {original}")
        if report["source_jvp_code_sha256"] != sha(workspace / "ganar/sensitivity/implicit_jvp.py"):
            raise ValueError(f"JVP code changed: {system}")
        system_code = workspace / "ganar/systems" / {
            "ieee118_acpf": "ac_power_flow.py", "kuramoto64": "kuramoto.py",
            "nonlinear_heat_fem": "nonlinear_heat.py"}[system]
        if report["source_system_code_sha256"] != sha(system_code):
            raise ValueError(f"physical system code changed: {system}")
        with ratio_path.open(newline="") as stream:
            signals = list(csv.DictReader(stream))
        if len(signals) != 8 or {row["target_family"] for row in signals} != {"rho", "pi"}:
            raise ValueError(f"incomplete signal ratios: {system}")
        for family in ("rho", "pi"):
            minimum = min(float(row["eta_nonlinear_response"]) for row in signals
                          if row["target_family"] == family)
            if not np.isclose(minimum, report["target_minima"][family], rtol=0, atol=1e-14):
                raise ValueError(f"signal minimum changed: {system} {family}")
        rows.append({"system": system, "centers": n,
                     "jvp_factorizations": report["jvp_factorizations"],
                     "linear_rhs_actions": report["linear_rhs_actions"],
                     "physical_solver_calls": report["physical_solver_calls"],
                     "elapsed_seconds": report["elapsed_seconds"],
                     "eta_rho_min": report["target_minima"]["rho"],
                     "eta_alloc_min": report["target_minima"]["pi"],
                     "max_center_residual_rms": max(residual),
                     "status": "RETROSPECTIVE_ARCHIVED_BANK_JVP_DENOMINATOR"})
        artifacts[system] = {"status_sha256": sha(status_path),
                             "signal_ratios_sha256": sha(ratio_path),
                             "vectors_sha256": sha(vector_path)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cost_path = args.out.with_name("jvp_retrospective_cost.csv")
    with cost_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    result = {"status": "PASS", "systems": len(rows),
              "centers": sum(row["centers"] for row in rows),
              "jvp_factorizations": sum(row["jvp_factorizations"] for row in rows),
              "linear_rhs_actions": sum(row["linear_rhs_actions"] for row in rows),
              "system_artifacts": artifacts,
              "source_root": str(source), "audit_root": str(audit),
              "warning": "Retrospective archived-bank audit, not prespecified Appendix J certification"}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
