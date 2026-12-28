"""Apply submitted Appendix J thresholds to archived geometry evidence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rebuttal.recompute_archived_gate import rows_for, sha


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jvp-root", type=Path)
    args = parser.parse_args()
    root = args.source_root.resolve()
    rows = []
    for system in SYSTEMS:
        meta_path = root / "data_store/geometry" / system / "geometry.json"
        array_path = meta_path.with_suffix(".npz")
        meta = json.loads(meta_path.read_text())
        with np.load(array_path) as arrays:
            valid = arrays["valid"]
            n_centers = len(arrays["centers"])
        projector = np.asarray(meta["projector"], dtype=np.float64)
        rank = int(meta["rank"])
        eig = np.asarray(meta["eigenvalues"], dtype=np.float64)
        scale = float(meta["h_rho"])
        scale_idx = [0.02, 0.01, 0.005, 0.0025].index(scale)
        moment_coverage = float(np.mean(np.all(valid[:, scale_idx], axis=1)))
        epsilon = np.finfo(np.float64).eps
        values = {
            "E_proj": (meta["GRG_metrics"]["projection_error"], "<=0.25", 0.25, "max"),
            "rank_nontrivial": (float(1 <= rank < projector.shape[0]), "=1", 1.0, "min"),
            "g_R": ((eig[rank - 1] - eig[rank]) / (eig[0] + 100 * epsilon), ">=1e-8", 1e-8, "min"),
            "Q_sub": (meta["GRG_metrics"]["Q_sub"], ">=0.90", 0.90, "min"),
            "E_sym": (float(np.linalg.norm(projector - projector.T)), "<=1e-10", 1e-10, "max"),
            "E_idem": (float(np.linalg.norm(projector @ projector - projector)), "<=1e-10", 1e-10, "max"),
            "E_trace": (float(abs(np.trace(projector) - rank)), "<=1e-10", 1e-10, "max"),
            "f_moment": (moment_coverage, ">=0.95", 0.95, "min"),
            "Q_int": (meta["GRG_metrics"]["Q_int"], ">=0.90", 0.90, "min"),
            "f_rho": (meta["coverage"], ">=0.95", 0.95, "min"),
        }
        for name, (value, threshold_text, threshold, direction) in values.items():
            passed = value <= threshold if direction == "max" else value >= threshold
            rows.append({"system": system, "metric": name, "value": value,
                         "threshold": threshold_text, "pass": passed,
                         "status": "MEASURED", "source": str(array_path if name == "f_moment"
                                                                else meta_path),
                         "scale": scale, "sample_count": n_centers,
                         "protocol": "ARCHIVED_GEOMETRY_BANK_NOT_FINAL_J"})
        for name, threshold in (("JVP_FD_certificate", "prespecified"),
                                ("f_alloc", ">=0.95"), ("f_alloc_AB", ">=0.95"),
                                ("Q_alloc", ">=0.90"), ("S_rho", ">=2"),
                                ("S_pi", ">=2"), ("eta_rho_min", ">=1e-8"),
                                ("eta_alloc_min", ">=1e-8"),
                                ("scale_int", "<=0.25"), ("scale_alloc", "<=0.25")):
            rows.append({"system": system, "metric": name, "value": "",
                         "threshold": threshold, "pass": "", "status": "NOT_MEASURED",
                         "source": "", "scale": scale, "sample_count": n_centers,
                         "protocol": "ARCHIVED_GEOMETRY_BANK_NOT_FINAL_J"})
    indexed = {(row["system"], row["metric"]): row for row in rows}
    for system in SYSTEMS:
        for measured in rows_for(system, root):
            key = (system, measured["metric"])
            row = indexed.get(key)
            if row is None:
                row = {"system": system, "metric": measured["metric"],
                       "threshold": measured["threshold"]}
                rows.append(row)
                indexed[key] = row
            row.update({"value": measured["value"], "pass": measured["pass"],
                        "status": "RECOMPUTED_ARCHIVED_BANK", "source": measured["source"],
                        "scale": measured["scale"], "sample_count": measured["sample_count"],
                        "protocol": "ARCHIVED_GEOMETRY_BANK_NOT_FINAL_J"})
    if args.jvp_root is not None:
        jvp_root = args.jvp_root.resolve()
        verification = json.loads((jvp_root / "verification.json").read_text())
        if verification["status"] != "PASS" or verification["systems"] != len(SYSTEMS):
            raise ValueError("full archived-bank JVP audit has not been verified")
        for system in SYSTEMS:
            report_path = jvp_root / system / "status.json"
            if sha(report_path) != verification["system_artifacts"][system]["status_sha256"]:
                raise ValueError(f"JVP report changed after verification: {system}")
            ratios_path = jvp_root / system / "signal_ratios.csv"
            if sha(ratios_path) != verification["system_artifacts"][system]["signal_ratios_sha256"]:
                raise ValueError(f"JVP signal ratios changed after verification: {system}")
            report = json.loads(report_path.read_text())
            if report["status"] != "RETROSPECTIVE_COMPLETE":
                raise ValueError(f"incomplete JVP audit: {system}")
            for metric, family in (("eta_rho_min", "rho"), ("eta_alloc_min", "pi")):
                row = indexed[(system, metric)]
                value = report["target_minima"][family]
                row.update({"value": value, "pass": value >= 1e-8,
                            "status": "RETROSPECTIVE_RECOMPUTED_ARCHIVED_BANK",
                            "source": str(report_path), "sample_count": report["centers_processed"],
                            "protocol": "ARCHIVED_GEOMETRY_BANK_NOT_FINAL_J"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({system: {"failed_measured": [r["metric"] for r in rows
                              if r["system"] == system and r["pass"] is False],
                              "unmeasured": sum(r["system"] == system and r["status"] == "NOT_MEASURED"
                                                for r in rows)} for system in SYSTEMS}, indent=2))


if __name__ == "__main__":
    main()
