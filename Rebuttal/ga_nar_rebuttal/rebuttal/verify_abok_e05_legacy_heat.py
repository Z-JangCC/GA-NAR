"""Replay the legacy Heat equal-nominal-call cost comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, out: Path) -> dict:
    root, out = root.resolve(), out.resolve()
    dataset_path = root.parent.parent / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/nonlinear_heat_fem/dataset.npz"
    label_path = root / "rebuttal_runs/E05_HEAT_EQUAL_SOLVER_LABELS_V1/labels.npz"
    quality_path = root / "audits/e05_heat_equal_solver_label_quality.json"
    with np.load(dataset_path, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    with np.load(label_path, allow_pickle=False) as labels:
        labels_q = labels["q"]
    quality = json.loads(quality_path.read_text())
    if (quality["status"] != "E05_HEAT_REAL_LABELS_EQUAL_NOMINAL_SOLVER_CALLS_VERIFIED" or
            quality["source_hashes"]["labels"] != sha(label_path) or
            quality["label_count"] != len(labels_q) or
            quality["test_used_for_selection"] or
            len(labels_q) != 40960):
        raise ValueError("legacy Heat comparison is not bound to the verified label pool")
    test = raw["test"].astype(int)
    target_std = ((raw["z"][test] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    physics = make_system("nonlinear_heat_fem")
    rows = []
    base = root / "rebuttal_runs/ABOK_E05_HEAT_LEGACY_EQUAL_CALLS_V1/nonlinear_heat_fem"
    for variant in ("legacy_n", "legacy_nplus"):
        for seed in (0, 1, 2):
            run = base / variant / str(seed)
            metrics_path = run / "metrics.json"
            checkpoint_path = run / "checkpoint.pt"
            vectors_path = run / "predictions_test.npz"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["variant"] != variant or metrics["seed"] != seed or
                    metrics["system"] != "nonlinear_heat_fem" or
                    metrics["test_used_for_selection"] or
                    metrics["paper_faithful_result"] or
                    metrics["extra_labels_sha256"] != sha(label_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                    metrics["vectors_sha256"] != sha(vectors_path) or
                    metrics["extra_label_count"] != (40960 if variant == "legacy_nplus" else 0)):
                raise ValueError(f"invalid legacy Heat cost run: {run}")
            with np.load(vectors_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError(f"test IDs differ: {run}")
                prediction_std = saved["prediction_std"].astype(np.float64)
                physical_prediction = saved["physical_prediction"].astype(np.float64)
            mse = float(np.mean((prediction_std - target_std) ** 2))
            residuals = [float(np.linalg.norm(physics.residual(pred, q)) /
                              math.sqrt(physics.state_dimension))
                         for pred, q in zip(physical_prediction, raw["q"][test])]
            if (not np.isclose(mse, metrics["standardized_test_mse"], rtol=1e-9, atol=1e-12) or
                    not np.isclose(np.mean(residuals), metrics["physical_residual_mean"], rtol=1e-9, atol=1e-12)):
                raise ValueError(f"legacy Heat metrics do not replay: {run}")
            rows.append({"variant": variant, "seed": seed,
                         "mse_std": mse,
                         "physical_residual_mean": float(np.mean(residuals)),
                         "training_wall_sec": metrics["training_wall_sec"],
                         "train_count": metrics["train_count"],
                         "extra_label_count": metrics["extra_label_count"],
                         "metrics_sha256": sha(metrics_path),
                         "checkpoint_sha256": sha(checkpoint_path),
                         "vectors_sha256": sha(vectors_path)})
    by_variant = {}
    for variant in ("legacy_n", "legacy_nplus"):
        members = [r for r in rows if r["variant"] == variant]
        by_variant[variant] = {
            "mse_mean": statistics.mean(r["mse_std"] for r in members),
            "mse_sample_sd": statistics.stdev(r["mse_std"] for r in members),
            "residual_mean": statistics.mean(r["physical_residual_mean"] for r in members),
            "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in members),
            "training_wall_mean_sec": statistics.mean(r["training_wall_sec"] for r in members),
        }
    pairs = []
    for seed in (0, 1, 2):
        d = {r["variant"]: r for r in rows if r["seed"] == seed}
        pairs.append({"seed": seed,
                      "legacy_nplus_minus_n_mse": d["legacy_nplus"]["mse_std"] - d["legacy_n"]["mse_std"],
                      "legacy_nplus_minus_n_residual": d["legacy_nplus"]["physical_residual_mean"] - d["legacy_n"]["physical_residual_mean"]})
    report = {"status": "PASS_HEAT_LEGACY_EQUAL_NOMINAL_CALLS_REPLAY",
              "jobs": 6, "label_count": 40960,
              "nominal_solver_calls_matched": True,
              "strict_wall_time_matched": False,
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "rows": rows, "by_variant": by_variant,
              "paired_differences": pairs,
              "label_wall_sec": quality["label_wall_sec"],
              "geometry_wall_sec": quality["corrected_geometry_wall_sec"],
              "source_sha256": {"labels": sha(label_path), "quality": sha(quality_path),
                                "dataset": sha(dataset_path), "code": sha(Path(__file__))},
              "claim_boundary": "Legacy anchor-only Heat path versus a 40960-label baseline under equal nominal continuation calls. Wall time is not equal and this is not paper-faithful mechanism evidence."}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"], "by_variant": report["by_variant"],
                      "paired_differences": report["paired_differences"]}, indent=2))


if __name__ == "__main__":
    main()
