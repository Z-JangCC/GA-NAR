"""Verify three paired Heat cohorts under the prospective solver-call label pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

from ganar.systems import make_system


SEEDS = (0, 1, 2)
COHORTS = {
    "baseline_n": "rebuttal_runs/E05_EQUAL_BUDGET_TRAINING/nonlinear_heat_fem/baseline_n",
    "baseline_nplus": "rebuttal_runs/E05_HEAT_EQUAL_SOLVER_TRAINING/nonlinear_heat_fem/baseline_nplus",
    "candidate_n_locked": "rebuttal_runs/E05_LOCKED_CANDIDATE/nonlinear_heat_fem/candidate_n",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    quality_path = root / "audits/e05_heat_equal_solver_label_quality.json"
    quality = json.loads(quality_path.read_text())
    if (quality["status"] != "E05_HEAT_REAL_LABELS_EQUAL_NOMINAL_SOLVER_CALLS_VERIFIED" or
            quality["label_count"] != 40960 or
            quality["nominal_label_solver_calls"] != quality["nominal_geometry_solver_calls"] or
            any(quality["split_overlaps"].values()) or quality["test_used_for_selection"]):
        raise ValueError("Heat prospective label pool is not verified")
    lock_path = root / "configs/development_hyperparameters.json"
    development = json.loads(lock_path.read_text())
    locked_scale = next(row["selected"]["adapter_scale"] for row in development["systems"]
                        if row["system"] == "nonlinear_heat_fem")
    if locked_scale != 0.1:
        raise ValueError("Heat candidate adapter scale is not validation locked")
    dataset_path = root.parents[1] / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/nonlinear_heat_fem/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as dataset:
        test = dataset["test"].astype(int)
        q_test = dataset["q"][test]
        target_std = ((dataset["z"][test] - dataset["z_mean"]) /
                      dataset["z_scale"]).astype(np.float32)
    system = make_system("nonlinear_heat_fem")
    rows = []
    for cohort, folder in COHORTS.items():
        for seed in SEEDS:
            metrics_path = root / folder / str(seed) / "metrics.json"
            checkpoint = metrics_path.with_name("checkpoint.pt")
            vectors = metrics_path.with_name("predictions_test.npz")
            metrics = json.loads(metrics_path.read_text())
            if (metrics["system"] != "nonlinear_heat_fem" or
                    int(metrics["seed"]) != seed or metrics["test_used_for_selection"] or
                    metrics["paper_faithful_result"] or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["vectors_sha256"] != sha(vectors) or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["train_count"] != (50960 if cohort == "baseline_nplus" else 10000)):
                raise ValueError(f"invalid Heat cohort artifact: {metrics_path}")
            if cohort == "baseline_nplus":
                if (metrics["protocol"] != "E05_HEAT_EQUAL_SOLVER_CALLS_V1_TRAINING" or
                        metrics["extra_label_count"] != 40960 or
                        metrics["extra_labels_sha256"] != quality["source_hashes"]["labels"] or
                        metrics["label_quality_audit_sha256"] != sha(quality_path) or
                        metrics["claim_boundary"] !=
                        "Exploratory equal nominal continuation-call comparison; measured label and geometry wall times differ. No G1/G2 certification or paper-faithful GA-NAR claim."):
                    raise ValueError(f"Heat N+deltaN protocol differs: {metrics_path}")
            elif metrics["extra_label_count"] != 0:
                raise ValueError(f"Heat N-only cohort has extra labels: {metrics_path}")
            if cohort == "candidate_n_locked" and metrics["adapter_scale"] != locked_scale:
                raise ValueError("Heat candidate adapter scale differs from validation lock")
            with np.load(vectors, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError("Heat test indices differ between cohorts")
                pred_std, pred_physical = saved["prediction_std"], saved["physical_prediction"]
            mse = float(np.mean((pred_std - target_std) ** 2))
            residual = float(np.mean([np.linalg.norm(system.residual(state, q)) /
                                      math.sqrt(system.state_dimension)
                                      for state, q in zip(pred_physical, q_test)]))
            if (not np.isclose(mse, metrics["standardized_test_mse"], rtol=0, atol=1e-10) or
                    not np.isclose(residual, metrics["physical_residual_mean"], rtol=0, atol=1e-10)):
                raise ValueError(f"Heat MSE/residual differs from prediction vectors: {vectors}")
            rows.append({"cohort": cohort, "seed": seed, "test_mse_std": mse,
                         "physical_residual_mean": residual,
                         "training_wall_sec": metrics["training_wall_sec"],
                         "best_epoch": metrics["best_epoch"],
                         "train_count": metrics["train_count"],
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
            "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in members),
            "training_wall_mean_sec": statistics.mean(row["training_wall_sec"] for row in members),
        }
    paired = []
    for seed in SEEDS:
        row = {item["cohort"]: item for item in rows if item["seed"] == seed}
        paired.append({"seed": seed,
                       "candidate_minus_baseline_n_mse": row["candidate_n_locked"]["test_mse_std"] - row["baseline_n"]["test_mse_std"],
                       "candidate_minus_baseline_nplus_mse": row["candidate_n_locked"]["test_mse_std"] - row["baseline_nplus"]["test_mse_std"],
                       "candidate_minus_baseline_n_residual": row["candidate_n_locked"]["physical_residual_mean"] - row["baseline_n"]["physical_residual_mean"],
                       "candidate_minus_baseline_nplus_residual": row["candidate_n_locked"]["physical_residual_mean"] - row["baseline_nplus"]["physical_residual_mean"]})
    report = {"status": "E05_HEAT_EQUAL_NOMINAL_SOLVER_9_RUNS_VERIFIED",
              "system": "nonlinear_heat_fem", "seeds": list(SEEDS),
              "cohorts": list(COHORTS), "jobs": len(rows),
              "extra_label_count": quality["label_count"],
              "label_wall_sec": quality["label_wall_sec"],
              "geometry_wall_sec": quality["corrected_geometry_wall_sec"],
              "label_to_geometry_wall_ratio": quality["corrected_label_to_geometry_wall_ratio"],
              "nominal_solver_calls_matched": True,
              "strict_wall_time_matched": False,
              "test_used_for_selection": False, "paper_faithful_result": False,
              "rows": rows, "by_cohort": by_cohort, "paired_differences": paired,
              "source_hashes": {"label_quality": sha(quality_path),
                                "development_lock": sha(lock_path),
                                "code": sha(Path(__file__))},
              "scope": "Three paired Heat cohorts with 40960 prospective real labels and equal nominal continuation-call counts. Wall time differs and geometry gate is not certified. All MSE and physical residuals are independently recomputed from saved prediction vectors."}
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
                      "by_cohort": report["by_cohort"]}, indent=2))


if __name__ == "__main__":
    main()
