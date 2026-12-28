"""Replay submitted Table 2 checkpoints without constructing the mutating runner."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="only the first lineage row")
    args = parser.parse_args()
    source = args.source_root.resolve()
    lineage_path = args.lineage.resolve()
    out = args.out.resolve()
    sys.path.insert(0, str(source / "src"))
    from nonlinear_geometry.config import get_profile
    from nonlinear_geometry.data import DatasetBundle
    from nonlinear_geometry.experiments import ExperimentRunner
    from nonlinear_geometry.metrics import (batched_predict, overall_errors,
                                            pointwise_normalized_errors)
    from nonlinear_geometry.models import ModelSpec, build_model
    from nonlinear_geometry.training import Standardizer

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Table 2 replay requires the archived CUDA/high precision path")
    with lineage_path.open(newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    if len(all_rows) != 210 or len({row["job_id"] for row in all_rows}) != 210:
        raise ValueError("Table 2 lineage must contain 210 distinct jobs")
    rows = all_rows[:1] if args.smoke else all_rows
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.profile = get_profile("full")
    bundles = {}
    provenance = {name: sha(source / "src/nonlinear_geometry" / f"{name}.py")
                  for name in ("experiments", "models", "metrics", "training", "data")}
    output_rows = []
    started = time.perf_counter()
    for index, source_row in enumerate(rows, 1):
        system = source_row["system"]
        job_id = source_row["job_id"]
        run_dir = out / system / source_row["model"] / source_row["condition"] / source_row["seed"]
        try:
            if system not in bundles:
                data_path = source / "data/full" / runner._bundle_key(system, {}, False)
                if not data_path.is_file():
                    raise FileNotFoundError(data_path)
                bundles[system] = (DatasetBundle.load(data_path), data_path, sha(data_path))
            bundle, data_path, data_hash = bundles[system]
            checkpoint_path = Path(source_row["checkpoint_path"])
            diagnostic_path = source / "results/full/diagnostics" / f"{job_id}.npz"
            if sha(checkpoint_path) != source_row["checkpoint_sha256"]:
                raise ValueError("checkpoint SHA differs from lineage")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            spec = ModelSpec(**checkpoint["metadata"]["model_spec"])
            model = build_model(spec, bundle.x_test.shape[1], bundle.y_test.shape[1])
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model = model.to(device)
            standardizer = Standardizer.from_dict(checkpoint["target_standardizer"])
            prediction = batched_predict(model, bundle.x_test, standardizer, device=device)
            score = overall_errors(bundle.y_test, prediction, standardizer.scale).nrmse
            point = pointwise_normalized_errors(bundle.y_test, prediction,
                                                standardizer.scale).normalized_rmse
            with np.load(diagnostic_path) as diagnostic:
                archived_point = diagnostic["test_point_nrmse"]
            if point.shape != archived_point.shape:
                raise ValueError("test point diagnostic shape changed")
            point_max_error = float(np.max(np.abs(point - archived_point)))
            nrmse_error = abs(score - float(source_row["nrmse"]))
            run_dir.mkdir(parents=True, exist_ok=True)
            vectors = run_dir / "predictions_test.npz"
            np.savez_compressed(vectors, prediction=prediction,
                                pointwise_nrmse=point)
            result = {
                "experiment_id": "E00_TABLE2_REPLAY", "protocol_id": "nonlinear_geometry_design_v4_training_v8",
                "job_id": job_id, "system": system, "model": source_row["model"],
                "condition": source_row["condition"], "seed": int(source_row["seed"]),
                "source_nrmse": float(source_row["nrmse"]), "replayed_nrmse": score,
                "nrmse_abs_error": nrmse_error,
                "pointwise_max_abs_error": point_max_error,
                "n_test": len(bundle.x_test), "device": str(device),
                "device_name": torch.cuda.get_device_name(device),
                "matmul_precision": torch.get_float32_matmul_precision(),
                "source_checkpoint": str(checkpoint_path),
                "source_checkpoint_sha256": source_row["checkpoint_sha256"],
                "source_job_sha256": source_row["job_sha256"],
                "source_data": str(data_path), "source_data_sha256": data_hash,
                "source_diagnostic": str(diagnostic_path),
                "source_diagnostic_sha256": sha(diagnostic_path),
                "prediction_sha256": array_sha(prediction),
                "pointwise_sha256": array_sha(point),
                "status": "REPLAYED" if nrmse_error <= 1e-10 and point_max_error <= 1e-6
                          else "MISMATCH",
            }
            write_json(run_dir / "metrics.json", result)
            write_json(run_dir / "artifact_manifest.json", {
                "vectors_sha256": sha(vectors),
                "checkpoint_sha256": source_row["checkpoint_sha256"],
                "data_sha256": data_hash,
                "diagnostic_sha256": result["source_diagnostic_sha256"],
                "code_sha256": provenance,
            })
            output_rows.append(result)
            print(f"{index}/{len(rows)} {job_id}: nrmse_error={nrmse_error:.3g} "
                  f"point_error={point_max_error:.3g}", flush=True)
            if result["status"] != "REPLAYED":
                raise ValueError(f"checkpoint replay mismatch: {job_id}")
        except Exception as exc:
            run_dir.mkdir(parents=True, exist_ok=True)
            write_json(run_dir / "failed_run.json", {"job_id": job_id,
                         "status": "FAIL", "failure_reason": str(exc),
                         "jobs_completed_before_failure": len(output_rows)})
            raise
    summary_path = out / "replayed_table2.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader(); writer.writerows(output_rows)
    summary = {"status": "PASS", "runs": len(output_rows),
               "expected_runs": len(rows),
               "max_nrmse_abs_error": max(row["nrmse_abs_error"] for row in output_rows),
               "max_pointwise_abs_error": max(row["pointwise_max_abs_error"] for row in output_rows),
               "elapsed_seconds": time.perf_counter() - started,
               "device": str(device),
               "matmul_precision": torch.get_float32_matmul_precision(),
               "source_code_sha256": provenance}
    write_json(out / "replay_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
