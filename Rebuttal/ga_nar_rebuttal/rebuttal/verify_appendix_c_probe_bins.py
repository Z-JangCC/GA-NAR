"""Recompute Appendix C quintiles from archived per-probe diagnostic vectors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(source_root: Path, lineage_path: Path, replay_root: Path,
           output: Path) -> dict:
    source_root, lineage_path, replay_root, output = (
        source_root.resolve(), lineage_path.resolve(), replay_root.resolve(),
        output.resolve())
    lineage = json.loads(lineage_path.read_text())
    if (lineage["status"] != "PASS_100_FROZEN_PDF_POINTS_MATCH_300_ORIGINAL_QUINTILE_ROWS" or
            lineage["source_jobs"] != 60 or len(lineage["job_bindings"]) != 60):
        raise ValueError("Appendix C PDF-to-job lineage must pass first")
    source = source_root / "results/full"
    rows = []
    diagnostic_hashes = {}
    for binding in lineage["job_bindings"]:
        job_id = binding["job_id"]
        job_path = source / "jobs" / f"{job_id}.json"
        diagnostic_path = source / "diagnostics" / f"{job_id}.npz"
        archived = json.loads(job_path.read_text())
        if binding["job_sha256"] != sha(job_path):
            raise ValueError(f"original job JSON changed: {job_id}")
        replay_metrics = replay_root / binding["system"] / binding["model"] / "physics" / str(binding["seed"]) / "metrics.json"
        replay = json.loads(replay_metrics.read_text())
        diagnostic_sha = sha(diagnostic_path)
        if (replay["job_id"] != job_id or replay["status"] != "REPLAYED" or
                replay["source_diagnostic_sha256"] != diagnostic_sha or
                replay["source_checkpoint_sha256"] != binding["checkpoint_sha256"]):
            raise ValueError(f"cached probe diagnostic does not bind to checkpoint replay: {job_id}")
        with np.load(diagnostic_path, allow_pickle=False) as data:
            kappa = np.asarray(data["probe_kappa_true"], dtype=np.float64)
            point_error = np.asarray(data["probe_nrmse"], dtype=np.float64)
        n = len(kappa)
        if (n < 5 or point_error.shape != kappa.shape or
                not np.isfinite(kappa).all() or not np.isfinite(point_error).all() or
                np.any(point_error < 0)):
            raise ValueError(f"invalid per-probe vectors: {job_id}")
        order = np.argsort(kappa, kind="stable")
        labels = np.empty(n, dtype=np.int64)
        labels[order] = np.floor(np.arange(n) * 5 / n).astype(np.int64)
        expected = {row["quintile"]: row for row in archived["quintiles"]}
        if set(expected) != {"Q1", "Q2", "Q3", "Q4", "Q5"}:
            raise ValueError(f"missing original quintile rows: {job_id}")
        for index in range(5):
            selected = labels == index
            label = f"Q{index + 1}"
            source_row = expected[label]
            mean = float(np.mean(kappa[selected]))
            median = float(np.median(kappa[selected]))
            nrmse = float(np.sqrt(np.mean(point_error[selected]**2)))
            if (int(selected.sum()) != source_row["count"] or
                    not np.isclose(mean, source_row["kappa_mean"], rtol=1e-6, atol=1e-8) or
                    not np.isclose(median, source_row["kappa_median"], rtol=1e-6, atol=1e-8) or
                    not np.isclose(nrmse, source_row["nrmse"], rtol=1e-6, atol=1e-9)):
                raise ValueError(f"cached probe quintile differs from job JSON: {job_id}/{label}")
            rows.append({"job_id": job_id, "system": binding["system"],
                         "model": binding["model"], "seed": binding["seed"],
                         "quintile": label, "count": int(selected.sum()),
                         "source_count": source_row["count"],
                         "recomputed_kappa_mean": mean,
                         "source_kappa_mean": source_row["kappa_mean"],
                         "kappa_mean_abs_difference": abs(mean - source_row["kappa_mean"]),
                         "recomputed_kappa_median": median,
                         "source_kappa_median": source_row["kappa_median"],
                         "kappa_median_abs_difference": abs(median - source_row["kappa_median"]),
                         "recomputed_nrmse": nrmse,
                         "source_nrmse": source_row["nrmse"],
                         "nrmse_abs_difference": abs(nrmse - source_row["nrmse"]),
                         "diagnostic_sha256": diagnostic_sha,
                         "replay_metrics_sha256": sha(replay_metrics)})
        diagnostic_hashes[job_id] = diagnostic_sha
    if len(rows) != 300 or len(diagnostic_hashes) != 60:
        raise ValueError("probe-vector quintile audit did not cover all plotted jobs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_300_QUINTILES_FROM_CACHED_PER_PROBE_VECTORS",
              "jobs": 60, "quintile_rows": len(rows),
              "max_kappa_mean_abs_difference": max(row["kappa_mean_abs_difference"] for row in rows),
              "max_kappa_median_abs_difference": max(row["kappa_median_abs_difference"] for row in rows),
              "max_nrmse_abs_difference": max(row["nrmse_abs_difference"] for row in rows),
              "appendix_c_lineage_sha256": sha(lineage_path),
              "rows_csv_sha256": sha(output.with_suffix(".csv")),
              "diagnostic_hashes": diagnostic_hashes,
              "metrics_code_sha256": sha(source_root / "src/nonlinear_geometry/metrics.py"),
              "experiments_code_sha256": sha(source_root / "src/nonlinear_geometry/experiments.py"),
              "per_sample_cached_diagnostics_verified": True,
              "physical_probe_solutions_recomputed": False,
              "claim_boundary": "Q1-Q5 counts, cached true-kappa means/medians and NRMSE are independently regrouped from stored float32 per-probe vectors and bound to current checkpoint replay. Physical probe endpoints and true kappa were not recomputed from the solver."}
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--appendix-c-lineage", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.source_root, args.appendix_c_lineage,
                    args.replay_root, args.out)
    print(json.dumps({key: report[key] for key in (
        "status", "jobs", "quintile_rows", "max_kappa_mean_abs_difference",
        "max_kappa_median_abs_difference", "max_nrmse_abs_difference",
        "physical_probe_solutions_recomputed")}, indent=2))


if __name__ == "__main__":
    main()
