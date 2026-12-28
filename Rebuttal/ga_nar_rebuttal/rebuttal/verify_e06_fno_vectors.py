"""Verify archived Heat FNO replay vectors and source bindings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.systems import make_system


SPOT_INDICES = (0, 500, 999)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def verify(workspace: Path, run_root: Path) -> dict:
    workspace, run_root = workspace.resolve(), run_root.resolve()
    audit = run_root / "E06_LEGACY_FNO_DIAGNOSTIC"
    status = json.loads((audit / "status.json").read_text())
    summary_path = audit / "replayed_fno.csv"
    with summary_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    dataset = workspace / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    if (status["status"] != "THREE_HISTORICAL_FNO_CHECKPOINTS_REPLAYED_NOT_FAIR_E06" or
            status["runs"] != 3 or len(rows) != 3 or
            status["dataset_sha256"] != sha(dataset) or
            status["replay_summary_sha256"] != sha(summary_path) or
            status["same_protocol_comparison"] is not False):
        raise ValueError("FNO replay summary or dataset binding is inconsistent")
    with np.load(dataset, allow_pickle=False) as data:
        test = data["test"].astype(int)
        q = data["q"][test]
        target = (data["z"][test] - data["z_mean"]) / data["z_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
    system = make_system("nonlinear_heat_fem")
    max_mse_error = 0.0
    max_residual_error = 0.0
    max_physical_spot_error = 0.0
    for row in rows:
        seed = int(row["seed"])
        if seed not in (0, 1, 2) or row["status"] != "REPLAYED_CHECKPOINT_NOT_FAIR_E06_COMPARISON":
            raise ValueError("unexpected FNO seed or replay status")
        run = audit / "nonlinear_heat_fem/reference/fno" / str(seed)
        metrics_path = run / "metrics.json"
        artifact = json.loads((run / "artifact_manifest.json").read_text())
        metrics = json.loads(metrics_path.read_text())
        vectors_path = run / "predictions_test.npz"
        source = workspace / "outputs/nonlinear_heat_fem/fno" / str(seed)
        source_metrics = json.loads((source / "metrics.json").read_text())
        checks = {
            "dataset_sha256": dataset,
            "source_metrics_sha256": source / "metrics.json",
            "checkpoint_sha256": source / "checkpoint.pt",
            "fno_code_sha256": workspace / "ganar/models/fno.py",
            "physical_code_sha256": workspace / "ganar/systems/nonlinear_heat.py",
            "replay_code_sha256": Path(__file__).with_name("replay_e06_legacy_fno.py"),
            "vectors_sha256": vectors_path,
        }
        if any(artifact[key] != sha(path) for key, path in checks.items()):
            raise ValueError(f"FNO seed {seed} source or artifact hash changed")
        if any(row[key] != ("" if metrics[key] is None else str(metrics[key])) for key in row):
            raise ValueError(f"FNO seed {seed} CSV row differs from per-run metrics")
        with np.load(vectors_path, allow_pickle=False) as vectors:
            ids, prediction, residual = (vectors["test_index"], vectors["prediction_std"],
                                          vectors["residual_raw"])
        if (not np.array_equal(ids, test) or prediction.shape != target.shape or
                residual.shape != target.shape or not np.isfinite(prediction).all() or
                not np.isfinite(residual).all() or
                artifact["prediction_sha256"] != array_sha(prediction) or
                artifact["residual_sha256"] != array_sha(residual)):
            raise ValueError(f"FNO seed {seed} saved vectors are incomplete")
        mse = float(np.mean((prediction - target)**2))
        residual_mean = float(np.mean(np.linalg.norm(residual, axis=1) /
                                      np.sqrt(residual.shape[1])))
        max_mse_error = max(max_mse_error, abs(mse - float(row["replayed_mse_std"])),
                            abs(mse - source_metrics["mse_std"]))
        max_residual_error = max(max_residual_error,
                                 abs(residual_mean - float(row["replayed_residual_norm_mean"])),
                                 abs(residual_mean - source_metrics["mean_physical_residual"]))
        for index in SPOT_INDICES:
            state = prediction[index] * z_scale + z_mean
            direct = system.residual(state, q[index])
            max_physical_spot_error = max(max_physical_spot_error,
                                          float(np.max(np.abs(direct - residual[index]))))
    if max_mse_error > 1e-12 or max_residual_error > 1e-10 or max_physical_spot_error > 1e-10:
        raise ValueError("FNO vector recomputation differs from archived result")
    return {"status": "PASS_THREE_FNO_CHECKPOINT_VECTOR_REPLAYS",
            "runs": 3, "test_rows_per_run": len(test),
            "physical_residual_spot_checks": len(SPOT_INDICES) * 3,
            "max_mse_abs_error": max_mse_error,
            "max_residual_mean_abs_error": max_residual_error,
            "max_physical_spot_abs_error": max_physical_spot_error,
            "dataset_sha256": sha(dataset),
            "replay_summary_sha256": sha(summary_path),
            "fno_source_code_sha256": sha(workspace / "ganar/models/fno.py"),
            "same_protocol_comparison": False,
            "scientific_performance_claim": False,
            "scope": "Three archived FNO checkpoints replayed on their original Heat dataset. This does not compare FNO fairly to main legacy or paper-faithful GANR."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace, args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
