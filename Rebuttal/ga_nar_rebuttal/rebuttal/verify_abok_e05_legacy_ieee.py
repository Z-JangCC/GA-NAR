"""Replay the legacy IEEE equal-nominal-call cost comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path, out: Path) -> dict:
    root, out = root.resolve(), out.resolve()
    workspace = root.parent.parent
    dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/ieee118_acpf/dataset.npz"
    label_path = root / "rebuttal_runs/ABOK_E05_IEEE_EQUAL_CALLS_V3_LABELS/labels.npz"
    quality_path = root / "audits/abok_e05_ieee_equal_calls_label_quality.json"
    with np.load(dataset_path, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    quality = json.loads(quality_path.read_text())
    if (quality["status"] != "PASS_INDEPENDENT_IEEE_V3_LABEL_QUALITY" or
            quality["source_sha256"]["labels"] != sha(label_path) or
            quality["label_count"] != 32768 or quality["test_used_for_selection"]):
        raise ValueError("legacy IEEE comparison is not bound to verified labels")
    test = raw["test"].astype(int)
    target_std = ((raw["z"][test] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    physics = make_system("ieee118_acpf")
    rows = []
    base = root / "rebuttal_runs/ABOK_E05_IEEE_LEGACY_EQUAL_CALLS_V1/ieee118_acpf"
    for variant in ("legacy_n", "legacy_nplus"):
        for seed in (0, 1, 2):
            run = base / variant / str(seed)
            metrics_path = run / "metrics.json"
            checkpoint_path = run / "checkpoint.pt"
            vectors_path = run / "predictions_test.npz"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["variant"] != variant or metrics["seed"] != seed or
                    metrics["system"] != "ieee118_acpf" or metrics["test_used_for_selection"] or
                    metrics["paper_faithful_result"] or metrics["extra_labels_sha256"] != sha(label_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                    metrics["vectors_sha256"] != sha(vectors_path) or
                    metrics["extra_label_count"] != (32768 if variant == "legacy_nplus" else 0)):
                raise ValueError(f"invalid legacy IEEE cost run: {run}")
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
                raise ValueError(f"legacy IEEE metrics do not replay: {run}")
            rows.append({"variant": variant, "seed": seed, "mse_std": mse,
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
    report = {"status": "PASS_IEEE_LEGACY_EQUAL_NOMINAL_CALLS_REPLAY",
              "jobs": 6, "label_count": 32768, "nominal_solver_calls_matched": True,
              "strict_wall_time_matched": False, "test_used_for_selection": False,
              "paper_faithful_result": False, "rows": rows, "by_variant": by_variant,
              "paired_differences": pairs, "label_wall_sec": quality["label_wall_sec"],
              "geometry_wall_sec": quality["geometry_wall_sec"],
              "source_sha256": {"labels": sha(label_path), "quality": sha(quality_path),
                                "dataset": sha(dataset_path), "code": sha(Path(__file__))},
              "claim_boundary": "Legacy anchor-only IEEE path versus 32768 real labels under equal nominal continuation calls. Wall time is not equal; all seed outcomes are retained."}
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
