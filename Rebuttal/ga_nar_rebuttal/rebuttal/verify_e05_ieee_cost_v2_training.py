"""Verify paired IEEE cost-sensitivity runs with the prospective label pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


SEEDS = (0, 1, 2)
COHORTS = {
    "baseline_n": "rebuttal_runs/E05_EQUAL_BUDGET_TRAINING/ieee118_acpf/baseline_n",
    "baseline_nplus_v2": "rebuttal_runs/E05_IEEE_LABEL_COST_V2_TRAINING/ieee118_acpf/baseline_nplus",
    "candidate_n_locked": "rebuttal_runs/E05_LOCKED_CANDIDATE/ieee118_acpf/candidate_n",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    quality_path = root / "audits/e05_ieee_cost_v2_quality.json"
    quality = json.loads(quality_path.read_text())
    if (quality["status"] != "E05_IEEE_V2_REAL_LABELS_QUALITY_VERIFIED" or
            quality["budget_claim_certified"] or quality["test_used_for_selection"]):
        raise ValueError("prospective IEEE label pool is not independently verified")
    development_path = root / "configs/development_hyperparameters.json"
    development = json.loads(development_path.read_text())
    ieee_lock = next(row["selected"]["adapter_scale"] for row in development["systems"]
                     if row["system"] == "ieee118_acpf")
    if ieee_lock != 0.01:
        raise ValueError("IEEE adapter scale differs from validation-only lock")
    with np.load(root / "data_store/processed/ieee118_acpf_v2/dataset.npz", allow_pickle=False) as dataset:
        test = dataset["test"].astype(int)
        target_std = ((dataset["z"][test] - dataset["z_mean"]) / dataset["z_scale"]).astype(np.float32)
    rows = []
    for cohort, folder in COHORTS.items():
        for seed in SEEDS:
            metrics_path = root / folder / str(seed) / "metrics.json"
            checkpoint = metrics_path.with_name("checkpoint.pt")
            vectors = metrics_path.with_name("predictions_test.npz")
            metrics = json.loads(metrics_path.read_text())
            if (metrics["system"] != "ieee118_acpf" or int(metrics["seed"]) != seed or
                    metrics["test_used_for_selection"] or metrics["paper_faithful_result"] or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["vectors_sha256"] != sha(vectors)):
                raise ValueError(f"invalid IEEE cost cohort artifact: {metrics_path}")
            with np.load(vectors, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError(f"IEEE test ID order differs: {vectors}")
                mse = float(np.mean((saved["prediction_std"] - target_std) ** 2))
            if abs(mse - metrics["standardized_test_mse"]) > 1e-10:
                raise ValueError(f"IEEE test MSE differs from prediction vector: {vectors}")
            if cohort == "baseline_nplus_v2":
                if (metrics["protocol"] != "E05_IEEE_LABEL_COST_CALIBRATION_V2_TRAINING" or
                        metrics["label_quality_audit_sha256"] != sha(quality_path) or
                        metrics["extra_labels_sha256"] != quality["source_hashes"]["labels"] or
                        metrics["train_count"] != 40000 or metrics["extra_label_count"] != 20000):
                    raise ValueError(f"IEEE v2 additional-label protocol differs: {metrics_path}")
            elif cohort == "baseline_n":
                if metrics["train_count"] != 20000 or metrics["extra_label_count"] != 0:
                    raise ValueError(f"IEEE N-only baseline differs: {metrics_path}")
            elif (metrics["adapter_scale"] != ieee_lock or
                  metrics["train_count"] != 20000 or metrics["extra_label_count"] != 0):
                raise ValueError(f"IEEE locked candidate differs: {metrics_path}")
            rows.append({"cohort": cohort, "seed": seed,
                         "test_mse_std": mse,
                         "physical_residual_mean": float(metrics["physical_residual_mean"]),
                         "training_wall_sec": float(metrics["training_wall_sec"]),
                         "train_count": int(metrics["train_count"]),
                         "metrics_sha256": sha(metrics_path),
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors)})
    by_cohort = {}
    for cohort in COHORTS:
        members = [row for row in rows if row["cohort"] == cohort]
        by_cohort[cohort] = {
            "mse_mean": statistics.mean(row["test_mse_std"] for row in members),
            "mse_sample_sd": statistics.stdev(row["test_mse_std"] for row in members),
            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in members),
            "training_wall_mean_sec": statistics.mean(row["training_wall_sec"] for row in members),
        }
    pairs = []
    for seed in SEEDS:
        by_name = {row["cohort"]: row for row in rows if row["seed"] == seed}
        pairs.append({"seed": seed,
                      "candidate_minus_baseline_n_mse": (by_name["candidate_n_locked"]["test_mse_std"] -
                                                         by_name["baseline_n"]["test_mse_std"]),
                      "candidate_minus_baseline_nplus_mse": (by_name["candidate_n_locked"]["test_mse_std"] -
                                                             by_name["baseline_nplus_v2"]["test_mse_std"]),
                      "baseline_nplus_minus_baseline_n_mse": (by_name["baseline_nplus_v2"]["test_mse_std"] -
                                                             by_name["baseline_n"]["test_mse_std"]),
                      "candidate_minus_baseline_n_residual": (by_name["candidate_n_locked"]["physical_residual_mean"] -
                                                              by_name["baseline_n"]["physical_residual_mean"]),
                      "candidate_minus_baseline_nplus_residual": (by_name["candidate_n_locked"]["physical_residual_mean"] -
                                                                  by_name["baseline_nplus_v2"]["physical_residual_mean"]),
                      "baseline_nplus_minus_baseline_n_residual": (by_name["baseline_nplus_v2"]["physical_residual_mean"] -
                                                                  by_name["baseline_n"]["physical_residual_mean"])})
    report = {"status": "E05_IEEE_V2_COST_SENSITIVITY_9_RUNS_VERIFIED",
              "system": "ieee118_acpf", "cohorts": list(COHORTS), "seeds": list(SEEDS),
              "jobs": len(rows), "label_count": quality["count"],
              "label_wall_sec": quality["label_wall_sec"],
              "geometry_wall_sec": quality["geometry_reference_wall_sec"],
              "label_to_geometry_wall_ratio": quality["label_to_geometry_wall_ratio"],
              "label_to_geometry_solver_call_ratio": (quality["nominal_continuation_solver_calls"] /
                                                      quality["geometry_solver_calls"]),
              "strict_equal_physics_budget": False,
              "test_used_for_selection": False, "paper_faithful_result": False,
              "rows": rows, "by_cohort": by_cohort, "paired_differences": pairs,
              "source_hashes": {"label_quality": sha(quality_path),
                                "development_lock": sha(development_path),
                                "code": sha(Path(__file__))},
              "scope": "Three paired IEEE cohorts with a prospectively fixed 20000-label pool. Wall time is close to the geometry measurement, while nominal solver calls are not equal. Candidate geometry gate remains failed; report all seed outcomes without a paper-faithful benefit claim."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "label_to_geometry_wall_ratio": report["label_to_geometry_wall_ratio"],
                      "by_cohort": report["by_cohort"]}, indent=2))


if __name__ == "__main__":
    main()
