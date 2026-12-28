"""Replay the prelocked second holdout of frozen V53 centered-pi models."""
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
from rebuttal import confirm_gypj_kuramoto_centered_pi_v54 as confirm


def replay(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(confirm.CONFIG.read_text())
    lock = json.loads(confirm.LOCK.read_text())
    quality = json.loads((confirm.HOLDOUT / "label_quality.json").read_text())
    summary_path = confirm.EVALUATION / "summary.json"
    summary = json.loads(summary_path.read_text())
    labels = confirm.HOLDOUT / "labels.npz"
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (summary["status"] != "GYPJ_CENTERED_PI_V54_FROZEN_CONFIRMATION_EVALUATED" or
            lock["status"] != "LOCKED_GYPJ_CENTERED_PI_V54_FROZEN_MODELS_HOLDOUT_UNREAD" or
            lock["source_hashes"]["config"] != sha(confirm.CONFIG) or
            lock["source_hashes"]["v53_lock"] != sha(confirm.training.LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            summary["source_hashes"]["lock"] != sha(confirm.LOCK) or
            summary["source_hashes"]["labels"] != sha(labels) or
            quality["lock_sha256"] != sha(confirm.LOCK) or
            quality["labels_sha256"] != sha(labels) or
            any(quality["exact_input_overlaps"].values()) or
            cfg["model_retraining_or_reselection"] or summary["test_or_holdout_used_for_selection"]):
        raise ValueError("V54 frozen-model or holdout provenance differs")
    expected_rows = {(row["variant"], row["seed"]): row for row in summary["rows"]}
    frozen = {(row["variant"], row["seed"]): row for row in lock["records"]}
    if len(expected_rows) != 15 or len(frozen) != 15:
        raise ValueError("V54 five-arm matrix incomplete")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system("kuramoto64")
    rows = []
    for seed in (0, 1, 2):
        for variant in confirm.MODES:
            expected = expected_rows[(variant, seed)]
            net, _, checkpoint = confirm.training.checkpoint(variant, seed, raw)
            vector = confirm.EVALUATION / variant / str(seed) / "vectors.npz"
            if (sha(checkpoint) != frozen[(variant, seed)]["checkpoint_sha256"] or
                    sha(checkpoint) != expected["checkpoint_sha256"] or
                    sha(vector) != expected["vectors_sha256"]):
                raise ValueError(f"V54 checkpoint or vector changed: {variant}/{seed}")
            with np.load(vector, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            if prediction.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("V54 prediction vector shape differs")
            spots = (0, len(q) // 2, len(q) - 1)
            with torch.no_grad():
                fresh = net(torch.as_tensor(x[list(spots)], dtype=torch.float64)).numpy()
            errors = [float(np.max(np.abs(fresh - prediction[list(spots)]))),
                      float(np.max(np.abs(state - (prediction * raw["z_scale"] + raw["z_mean"])))),
                      max(abs(float(np.linalg.norm(physics.residual(state[i], q[i])) /
                                        math.sqrt(physics.state_dimension)) - residual[i]) for i in spots)]
            mse, residual_mean = float(np.mean((prediction - y) ** 2)), float(residual.mean())
            if max(errors) > 2e-8 or abs(mse - expected["standardized_mse"]) > 1e-12 or \
                    abs(residual_mean - expected["physical_residual_mean"]) > 1e-12:
                raise ValueError(f"V54 metric differs: {variant}/{seed}")
            rows.append({"variant": variant, "seed": seed, "mse": mse,
                         "residual": residual_mean, "max_replay_error": max(errors)})
    means = {mode: {metric: statistics.mean(row[metric] for row in rows if row["variant"] == mode)
                    for metric in ("mse", "residual")} for mode in confirm.MODES}
    wins = {other: {metric: sum(
        next(row for row in rows if row["variant"] == "physical" and row["seed"] == seed)[metric] <
        next(row for row in rows if row["variant"] == other and row["seed"] == seed)[metric]
        for seed in (0, 1, 2)) for metric in ("mse", "residual")}
        for other in confirm.MODES if other != "physical"}
    if wins != summary["physical_win_counts"] or any(
        abs(means[mode][metric] - summary["means"][mode][metric]) > 1e-12
        for mode in confirm.MODES for metric in ("mse", "residual")):
        raise ValueError("V54 aggregate differs")
    result = {"status": "PASS_GYPJ_CENTERED_PI_V54_FROZEN_CONFIRMATION_REPLAY",
              "rows": rows, "means": means, "physical_win_counts": wins,
              "source_hashes": {"config": sha(confirm.CONFIG), "lock": sha(confirm.LOCK),
                                "labels": sha(labels), "evaluation": sha(summary_path),
                                "verifier": sha(Path(__file__))},
              "same_frozen_v53_models": True,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.out.resolve())
    print(json.dumps({key: report[key] for key in ("status", "means", "physical_win_counts")}, indent=2))


if __name__ == "__main__":
    main()
