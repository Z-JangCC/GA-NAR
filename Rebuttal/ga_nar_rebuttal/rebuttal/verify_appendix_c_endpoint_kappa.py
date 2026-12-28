"""Recompute true kappa from archived probe endpoint arrays, without solving."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(source_root: Path, appendix_lineage: Path, probe_bins: Path,
           replay_root: Path, output: Path) -> dict:
    source_root, appendix_lineage, probe_bins, replay_root, output = (
        source_root.resolve(), appendix_lineage.resolve(), probe_bins.resolve(),
        replay_root.resolve(), output.resolve())
    lineage = json.loads(appendix_lineage.read_text())
    bins = json.loads(probe_bins.read_text())
    if (lineage["source_jobs"] != 60 or bins["status"] !=
            "PASS_300_QUINTILES_FROM_CACHED_PER_PROBE_VECTORS"):
        raise ValueError("Appendix C lineage prerequisites are incomplete")
    sys.path.insert(0, str(source_root / "src"))
    from nonlinear_geometry.config import get_profile
    from nonlinear_geometry.experiments import ExperimentRunner
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.profile = get_profile("full")
    max_abs = 0.0
    max_rel = 0.0
    rows = []
    data_hashes = {}
    for binding in lineage["job_bindings"]:
        job_id = binding["job_id"]
        job = source_root / "results/full/jobs" / f"{job_id}.json"
        checkpoint = source_root / "results/full/checkpoints" / f"{job_id}.pt"
        diagnostic = source_root / "results/full/diagnostics" / f"{job_id}.npz"
        payload = json.loads(job.read_text())
        run = payload["run"]
        data_path = source_root / "data/full" / runner._bundle_key(run["system"], {}, False)
        if not data_path.exists():
            raise FileNotFoundError(data_path)
        data_hashes[str(data_path)] = sha(data_path)
        checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        standardizer = checkpoint_payload["target_standardizer"]
        mean = np.asarray(standardizer["mean"], dtype=np.float32)
        scale = np.asarray(standardizer["scale"], dtype=np.float32)
        with np.load(data_path, allow_pickle=False) as data, np.load(diagnostic, allow_pickle=False) as saved:
            valid = data["probe_valid"].all(axis=1)
            center = data["probe_y"][valid]
            plus = data["probe_y_plus"][valid]
            minus = data["probe_y_minus"][valid]
            steps = data["probe_steps"][valid]
            cached = saved["probe_kappa_true"].astype(np.float64)
        if (len(center) != len(cached) or plus.shape[0] != len(cached) or
                minus.shape[0] != len(cached) or steps.shape[0] != len(cached)):
            raise ValueError(f"probe array alignment failed: {job_id}")
        # Match the archived Standardizer: float32 transform first, then FP64
        # norm/mean for this audit.
        center_std = ((center - mean) / scale).astype(np.float32).astype(np.float64)
        plus_std = ((plus - mean) / scale).astype(np.float32).astype(np.float64)
        minus_std = ((minus - mean) / scale).astype(np.float32).astype(np.float64)
        recomputed = np.mean(np.linalg.norm(
            plus_std - 2 * center_std[:, None, :] + minus_std, axis=-1) /
            steps.astype(np.float64) ** 2, axis=1)
        difference = np.abs(recomputed - cached)
        relative = difference / np.maximum(np.abs(recomputed), 1e-12)
        max_abs = max(max_abs, float(np.max(difference)))
        max_rel = max(max_rel, float(np.max(relative)))
        rows.append({"job_id": job_id, "system": run["system"],
                     "model": run["model"], "seed": run["seed"],
                     "probe_centers": len(cached),
                     "data_path": str(data_path), "data_sha256": sha(data_path),
                     "checkpoint_sha256": sha(checkpoint),
                     "diagnostic_sha256": sha(diagnostic),
                     "max_abs_difference": float(np.max(difference)),
                     "max_relative_difference": float(np.max(relative)),
                     "status": "RECOMPUTED_FROM_SAVED_PROBE_ENDPOINT_ARRAYS"})
    if len(rows) != 60:
        raise ValueError("expected 60 endpoint-kappa jobs")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows_path = output.with_suffix(".csv")
    import csv
    with rows_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_60_TRUE_KAPPA_RECOMPUTED_FROM_SAVED_ENDPOINTS",
              "jobs": len(rows), "probe_centers_per_job": sorted({row["probe_centers"] for row in rows}),
              "max_abs_difference": max_abs, "max_relative_difference": max_rel,
              "appendix_c_lineage_sha256": sha(appendix_lineage),
              "probe_bin_verification_sha256": sha(probe_bins),
              "rows_csv_sha256": sha(rows_path),
              "data_hashes": data_hashes,
              "solver_calls": 0,
              "physical_probe_solutions_recomputed": False,
              "endpoint_arrays_reused": True,
              "claim_boundary": "True kappa is independently recomputed from archived probe center/endpoint arrays using each checkpoint's saved float32 target standardizer. No physical solver endpoint was rerun."}
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--appendix-lineage", type=Path, required=True)
    parser.add_argument("--probe-bins", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.source_root, args.appendix_lineage, args.probe_bins,
                    args.replay_root, args.out)
    print(json.dumps({key: report[key] for key in (
        "status", "jobs", "probe_centers_per_job", "max_abs_difference",
        "max_relative_difference", "solver_calls",
        "physical_probe_solutions_recomputed")}, indent=2))


if __name__ == "__main__":
    main()
