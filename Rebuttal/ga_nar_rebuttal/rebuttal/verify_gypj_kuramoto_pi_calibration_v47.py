"""Replay the equal-grid validation selection and frozen V47 holdout."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_kuramoto_pi_calibration_v47 import (
    CONFIG, LOCK, SCAN, HOLDOUT, EVALUATION, calibrated_forward, checkpoint,
)


def replay(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg, lock, scan = (json.loads(path.read_text()) for path in (CONFIG, LOCK, SCAN))
    summary_path = EVALUATION / "summary.json"
    summary = json.loads(summary_path.read_text())
    labels = HOLDOUT / "labels.npz"
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (summary["status"] != "GYPJ_KURAMOTO_PI_V47_EQUAL_GRID_HOLDOUT_EVALUATED" or
            scan["status"] != "PASS_GYPJ_KURAMOTO_PI_V47_VALIDATION_SCAN_HOLDOUT_UNREAD" or
            summary["source_hashes"]["validation_scan"] != sha(SCAN) or
            quality["validation_scan_sha256"] != sha(SCAN) or
            quality["labels_sha256"] != sha(labels) or
            any(quality["exact_input_overlaps"].values()) or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("V47 source, scan or holdout chain differs")
    if len(scan["rows"]) != 45:
        raise ValueError("V47 validation grid incomplete")
    selected = {}
    for mode in cfg["modes"]:
        means = {alpha: statistics.mean(r["validation_mse"] for r in scan["rows"]
                                         if r["mode"] == mode and r["alpha"] == alpha)
                 for alpha in cfg["pi_blend_grid"]}
        selected[mode] = min(means, key=lambda alpha: (means[alpha], alpha))
    if selected != scan["selected_alpha"] or selected != summary["selected_alpha"]:
        raise ValueError("V47 validation-only selection differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("kuramoto64")
    expected = {(r["mode"], r["seed"]): r for r in summary["rows"]}
    if len(expected) != 12:
        raise ValueError("V47 four-arm matrix incomplete")
    rows = []
    for seed in cfg["seeds"]:
        for mode in ("original", *cfg["modes"]):
            net, metrics, file = checkpoint(mode, seed, raw)
            vector = EVALUATION / mode / str(seed) / "vectors.npz"
            row = expected[(mode, seed)]
            if row["checkpoint_sha256"] != sha(file) or row["vectors_sha256"] != sha(vector):
                raise ValueError("V47 checkpoint or vector hash differs")
            with np.load(vector, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            if prediction.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("V47 vector shape differs")
            spots = [0, len(q) // 2, len(q) - 1]
            with torch.no_grad():
                input_spots = torch.as_tensor(x[spots], dtype=torch.float64)
                fresh = (net(input_spots) if mode == "original" else
                         calibrated_forward(net, input_spots, selected[mode])).numpy()
            errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                      float(np.max(np.abs(state - (prediction * raw["z_scale"] + raw["z_mean"])))),
                      max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                        math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)]
            mse, residual_mean = float(np.mean((prediction - y) ** 2)), float(residual.mean())
            if (max(errors) > 2e-8 or abs(mse - row["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - row["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"V47 metric or prediction mismatch: {mode}/{seed}")
            rows.append({"mode": mode, "seed": seed, "mse": mse,
                         "residual": residual_mean, "replay_max_error": max(errors)})
    modes = ("original", *cfg["modes"])
    means = {mode: {metric: statistics.mean(r[metric] for r in rows if r["mode"] == mode)
                    for metric in ("mse", "residual")} for mode in modes}
    wins = {other: {metric: sum(
        next(r for r in rows if r["mode"] == "physical" and r["seed"] == seed)[metric] <
        next(r for r in rows if r["mode"] == other and r["seed"] == seed)[metric]
        for seed in cfg["seeds"]) for metric in ("mse", "residual")}
        for other in modes if other != "physical"}
    if wins != summary["physical_win_counts"] or any(
        abs(means[mode][metric] - summary["means"][mode][metric]) > 1e-12
        for mode in modes for metric in ("mse", "residual")):
        raise ValueError("V47 aggregate differs")
    report = {"status": "PASS_GYPJ_KURAMOTO_PI_V47_VALIDATION_AND_HOLDOUT_REPLAY",
              "selected_alpha": selected, "rows": rows, "means": means,
              "physical_win_counts": wins,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "validation_scan": sha(SCAN), "labels": sha(labels),
                                "evaluation": sha(summary_path), "verifier": sha(Path(__file__))},
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = replay(args.out.resolve())
    print(json.dumps({k: result[k] for k in ("status", "selected_alpha", "physical_win_counts")}, indent=2))


if __name__ == "__main__": main()
