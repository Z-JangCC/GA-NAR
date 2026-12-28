"""Independent quality and outcome audit for ABok IEEE equal-call labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

from ganar.systems import make_system


COHORTS = {
    "baseline_n": "rebuttal_runs/E05_EQUAL_BUDGET_TRAINING/ieee118_acpf/baseline_n",
    "baseline_nplus_v3": "rebuttal_runs/ABOK_E05_IEEE_EQUAL_CALLS_V3_TRAINING/ieee118_acpf/baseline_nplus",
    "candidate_n_locked": "rebuttal_runs/E05_LOCKED_CANDIDATE/ieee118_acpf/candidate_n",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_hashes(values: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in values}


def quality(root: Path, config_path: Path, out: Path) -> dict:
    root, config_path = root.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    labels_dir = root / config["output_path"]
    labels_path = labels_dir / "labels.npz"
    report_path = labels_dir / "quality.json"
    report = json.loads(report_path.read_text())
    dataset_path = root / config["base_dataset"]
    old_path = root / config["prior_extra_label_pool"]
    cost_path = root / config["geometry_cost_audit"]
    if (report["status"] != "PASS_REAL_IEEE_LABELS_EQUAL_NOMINAL_CALLS_NOT_EQUAL_WALL" or
            report["source_sha256"]["config"] != sha(config_path) or
            report["source_sha256"]["labels"] != sha(labels_path) or
            report["source_sha256"]["base_dataset"] != sha(dataset_path) or
            report["source_sha256"]["geometry_cost"] != sha(cost_path) or
            report["source_sha256"]["prior_extra_pool"] != sha(old_path) or
            report["nominal_label_calls"] != report["nominal_geometry_calls"] or
            report["test_used_for_selection"] or report["paper_faithful_result"]):
        raise ValueError("v3 label provenance does not match the frozen inputs")
    with np.load(labels_path, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    with np.load(dataset_path, allow_pickle=False) as saved:
        original = saved["q"]
        splits = {name: saved[name].astype(int) for name in ("train", "val", "test")}
        removed = saved["removed_output_indices"].astype(int)
        fixed = saved["fixed_output_values"]
    with np.load(old_path, allow_pickle=False) as saved:
        old = saved["q"]
    if (q.shape != (32768, 99) or z.shape != (32768, 181) or
            not np.isfinite(q).all() or not np.isfinite(z).all() or
            not np.allclose(z[:, removed], fixed, rtol=0, atol=1e-10)):
        raise ValueError("v3 label shape, finiteness, or constant output is invalid")
    unique = row_hashes(q)
    overlaps = {name: len(unique & row_hashes(original[index]))
                for name, index in splits.items()}
    overlaps["prior_extra_pool"] = len(unique & row_hashes(old))
    if len(unique) != len(q) or any(overlaps.values()):
        raise ValueError("v3 labels overlap protected inputs")
    physics = make_system("ieee118_acpf")
    residual = np.array([
        np.linalg.norm(physics.residual(zz, qq)) / math.sqrt(physics.state_dimension)
        for qq, zz in zip(q, z)])
    if (not np.isfinite(residual).all() or residual.max() > 1e-8 or
            not np.isclose(residual.max(), report["max_physical_residual"],
                           rtol=1e-10, atol=1e-14)):
        raise ValueError("v3 labels do not replay physically")
    checked = {
        "status": "PASS_INDEPENDENT_IEEE_V3_LABEL_QUALITY",
        "label_count": len(q), "nominal_calls_matched": True,
        "label_wall_sec": report["label_wall_sec"],
        "geometry_wall_sec": report["geometry_wall_sec"],
        "max_physical_residual": float(residual.max()),
        "split_and_pool_overlaps": overlaps,
        "test_used_for_selection": False,
        "source_sha256": {"config": sha(config_path),
                          "generator_report": sha(report_path),
                          "labels": sha(labels_path),
                          "code": sha(Path(__file__))},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(checked, indent=2) + "\n")
    return checked


def training(root: Path, config_path: Path, quality_path: Path,
             out: Path) -> dict:
    root, config_path, quality_path = (path.resolve() for path in
                                      (root, config_path, quality_path))
    config = json.loads(config_path.read_text())
    checked = json.loads(quality_path.read_text())
    if checked["status"] != "PASS_INDEPENDENT_IEEE_V3_LABEL_QUALITY":
        raise ValueError("v3 labels have not passed independent quality audit")
    label_path = root / config["output_path"] / "labels.npz"
    dataset_path = root / config["base_dataset"]
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    test = raw["test"].astype(int)
    target_std = ((raw["z"][test] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    physics = make_system("ieee118_acpf")
    rows = []
    for cohort, folder in COHORTS.items():
        for seed in config["training_seeds"]:
            run = root / folder / str(seed)
            metrics_path = run / "metrics.json"
            checkpoint_path = run / "checkpoint.pt"
            vector_path = run / "predictions_test.npz"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["system"] != "ieee118_acpf" or metrics["seed"] != seed or
                    metrics["test_used_for_selection"] or metrics["paper_faithful_result"] or
                    metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                    metrics["vectors_sha256"] != sha(vector_path) or
                    metrics["dataset_sha256"] != sha(dataset_path)):
                raise ValueError(f"v3 comparison artifact is invalid: {run}")
            if cohort == "baseline_nplus_v3" and (
                    metrics["protocol"] != "ABOK_E05_IEEE_EQUAL_NOMINAL_CALLS_V3_TRAINING" or
                    metrics["label_quality_audit_sha256"] != sha(quality_path) or
                    metrics["extra_labels_sha256"] != sha(label_path) or
                    metrics["train_count"] != 52768 or
                    metrics["extra_label_count"] != 32768):
                raise ValueError(f"v3 extra-label training lock differs: {run}")
            if cohort == "candidate_n_locked" and (
                    metrics["adapter_scale"] != 0.01 or
                    metrics["train_count"] != 20000 or
                    metrics["extra_label_count"] != 0):
                raise ValueError(f"v3 candidate development lock differs: {run}")
            if cohort == "baseline_n" and (
                    metrics["train_count"] != 20000 or
                    metrics["extra_label_count"] != 0):
                raise ValueError(f"v3 N-only baseline differs: {run}")
            with np.load(vector_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError(f"v3 test IDs differ: {run}")
                pred_std = saved["prediction_std"].astype(np.float64)
                physical = saved["physical_prediction"].astype(np.float64)
            mse = float(np.mean((pred_std - target_std) ** 2))
            if not np.isclose(mse, metrics["standardized_test_mse"],
                              rtol=1e-9, atol=1e-12):
                raise ValueError(f"v3 MSE does not replay: {run}")
            residual = statistics.mean(
                float(np.linalg.norm(physics.residual(pred, qq)) /
                      math.sqrt(physics.state_dimension))
                for pred, qq in zip(physical, raw["q"][test]))
            if not np.isclose(residual, metrics["physical_residual_mean"],
                              rtol=1e-9, atol=1e-12):
                raise ValueError(f"v3 physical residual does not replay: {run}")
            rows.append({"cohort": cohort, "seed": seed,
                         "mse_std": mse, "physical_residual_mean": residual,
                         "training_wall_sec": metrics["training_wall_sec"],
                         "train_count": metrics["train_count"],
                         "metrics_sha256": sha(metrics_path),
                         "checkpoint_sha256": sha(checkpoint_path),
                         "vectors_sha256": sha(vector_path)})
    by_cohort = {}
    for cohort in COHORTS:
        selected = [r for r in rows if r["cohort"] == cohort]
        by_cohort[cohort] = {
            "mse_mean": statistics.mean(r["mse_std"] for r in selected),
            "mse_sample_sd": statistics.stdev(r["mse_std"] for r in selected),
            "residual_mean": statistics.mean(r["physical_residual_mean"] for r in selected),
            "residual_sample_sd": statistics.stdev(
                r["physical_residual_mean"] for r in selected),
            "training_wall_mean_sec": statistics.mean(
                r["training_wall_sec"] for r in selected),
        }
    paired = []
    for seed in config["training_seeds"]:
        values = {r["cohort"]: r for r in rows if r["seed"] == seed}
        paired.append({
            "seed": seed,
            "candidate_minus_extra_mse": values["candidate_n_locked"]["mse_std"] -
                                         values["baseline_nplus_v3"]["mse_std"],
            "candidate_minus_extra_residual":
                values["candidate_n_locked"]["physical_residual_mean"] -
                values["baseline_nplus_v3"]["physical_residual_mean"],
            "extra_minus_baseline_n_mse": values["baseline_nplus_v3"]["mse_std"] -
                                          values["baseline_n"]["mse_std"],
        })
    result = {
        "status": "PASS_IEEE_V3_NOMINAL_CALL_MATCHED_TRAINING_NOT_PAPER_CLAIM",
        "jobs": 9, "new_training_jobs": 3,
        "label_count": checked["label_count"],
        "nominal_solver_calls_matched": True,
        "strict_wall_time_matched": False,
        "label_wall_sec": checked["label_wall_sec"],
        "geometry_wall_sec": checked["geometry_wall_sec"],
        "label_to_geometry_wall_ratio": checked["label_wall_sec"] /
                                        checked["geometry_wall_sec"],
        "test_used_for_selection": False, "paper_faithful_result": False,
        "rows": rows, "by_cohort": by_cohort, "paired_differences": paired,
        "source_sha256": {"config": sha(config_path),
                          "label_quality": sha(quality_path),
                          "dataset": sha(dataset_path),
                          "code": sha(Path(__file__))},
        "scope": "Equal protocol-derived nominal continuation calls, not necessarily equal measured wall time or full physics work. Candidate has no certified local targets or Appendix J gate."
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    if args.training:
        if args.out is None:
            raise ValueError("training verification requires --out")
        result = training(args.root, args.config, args.quality, args.out)
        print(json.dumps({"status": result["status"],
                          "by_cohort": result["by_cohort"]}, indent=2))
    else:
        result = quality(args.root, args.config, args.quality)
        print(json.dumps({key: result[key] for key in
                          ("status", "label_count", "nominal_calls_matched",
                           "label_wall_sec", "max_physical_residual")}, indent=2))


if __name__ == "__main__":
    main()
