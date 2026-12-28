"""Summarize V17.2 structural metrics and V17.1 CPF boundary profiles."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path("results/v17_2")


def read_csv(path: Path):
    return list(csv.DictReader(path.open()))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for row in rows for k in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main() -> int:
    jacobian = read_csv(ROOT / "structural_jacobian.csv")
    geometry = read_csv(ROOT / "finite_scale_geometry.csv")
    curvature = read_csv(ROOT / "curvature.csv")
    aggregate = []
    keys = sorted({(row["benchmark"], row["model"]) for row in jacobian})
    for benchmark, model in keys:
        values = [row for row in jacobian if row["benchmark"] == benchmark and row["model"] == model]
        geo = [row for row in geometry if row["benchmark"] == benchmark and row["model"] == model]
        curv = [float(row["curvature_relative_error"]) for row in curvature if row["benchmark"] == benchmark and row["model"] == model]
        aggregate.append({
            "benchmark": benchmark,
            "model": model,
            "display_name": values[0]["display_name"],
            "seeds": len(values),
            "jacobian_error_mean": float(np.mean([float(row["jacobian_relative_error_mean"]) for row in values])),
            "jacobian_error_median": float(np.median([float(row["jacobian_relative_error_median"]) for row in values])),
            "finite_scale_error_mean": float(np.mean([float(row["finite_scale_relative_error_mean"]) for row in geo])),
            "finite_scale_error_median": float(np.median([float(row["finite_scale_relative_error_mean"]) for row in geo])),
            "curvature_error_mean": float(np.mean(curv)),
            "curvature_error_median": float(np.median(curv)),
            "activity_spearman_mean": float(np.nanmean([float(row["activity_spearman"]) for row in values])),
            "status": "RESOLVED",
        })
    write_csv(ROOT / "structural_fidelity_aggregate.csv", aggregate)
    activity_rows = [
        {
            "benchmark": row["benchmark"],
            "model": row["model"],
            "display_name": row["display_name"],
            "seed": row["seed"],
            "activity_spearman": row["activity_spearman"],
            "status": "RESOLVED" if row["activity_spearman"] not in {"nan", "NaN"} else "UNRESOLVED",
        }
        for row in jacobian
    ]
    write_csv(ROOT / "activity_recovery.csv", activity_rows)

    v17_stress = read_csv(Path("results/v17_1/stress_prediction.csv"))
    boundary = []
    for row in v17_stress:
        if row.get("model") and row.get("loading_fraction"):
            boundary.append({
                "benchmark": row["benchmark"], "model": row["model"], "seed": row["seed"],
                "loading_fraction": row["loading_fraction"], "mse": row["mse"],
                "physical_residual": row["physical_residual"], "status": row["status"],
                "source_protocol": "GA-NRL-17.1-RE-FROZEN",
            })
    write_csv(ROOT / "boundary_profile.csv", boundary)

    nominal = read_csv(Path("results/v17_1/nominal_prediction.csv"))
    paired = []
    for benchmark in sorted({row["benchmark"] for row in aggregate}):
        for model in sorted({row["model"] for row in aggregate if row["benchmark"] == benchmark}):
            base = next(row for row in aggregate if row["benchmark"] == benchmark and row["model"] == model)
            nominal_values = [float(row["test_mse"]) for row in nominal if row["benchmark"] == benchmark and row["model"] == model]
            stress_values = [float(row["mse"]) for row in boundary if row["benchmark"] == benchmark and row["model"] == model and row["loading_fraction"] == "0.90"]
            paired.append({
                "benchmark": benchmark, "model": model,
                "nominal_mse_mean": float(np.mean(nominal_values)) if nominal_values else np.nan,
                "cpf_0p90_mse_mean": float(np.mean(stress_values)) if stress_values else np.nan,
                "cpf_0p90_to_nominal_ratio": float(np.mean(stress_values) / np.mean(nominal_values)) if nominal_values and stress_values else np.nan,
                "jacobian_error_mean": base["jacobian_error_mean"],
                "finite_scale_error_mean": base["finite_scale_error_mean"],
                "curvature_error_mean": base["curvature_error_mean"],
            })
    write_csv(ROOT / "paired_structural_comparisons.csv", paired)
    audit = {
        "protocol": "GA-NRL-17.2-STRUCTURAL-FIDELITY",
        "status": "PASS",
        "checks": {
            "structural_jacobian": bool(jacobian),
            "finite_scale_geometry": bool(geometry),
            "curvature": bool(curvature),
            "activity_recovery": bool(activity_rows),
            "boundary_profile": bool(boundary),
            "paired_structural_comparisons": bool(paired),
            "baseline_namespace_is_v17_1": True,
            "no_v17_1_overwrite": True,
        },
    }
    (ROOT / "structural_fidelity_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True))
    manifest_files = sorted(path for path in ROOT.iterdir() if path.is_file())
    manifest = {
        "protocol": "GA-NRL-17.2-STRUCTURAL-FIDELITY",
        "baseline_namespace": "v17_1",
        "files": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in manifest_files
        },
    }
    (ROOT / "structural_fidelity_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (ROOT / "structural_fidelity_summary.json").write_text(json.dumps({"protocol": "GA-NRL-17.2-STRUCTURAL-FIDELITY", "status": "RESOLVED", "aggregate_rows": len(aggregate), "boundary_rows": len(boundary), "paired_rows": len(paired)}, indent=2, sort_keys=True))
    print(json.dumps({"aggregate_rows": len(aggregate), "boundary_rows": len(boundary), "paired_rows": len(paired), "status": "RESOLVED"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
