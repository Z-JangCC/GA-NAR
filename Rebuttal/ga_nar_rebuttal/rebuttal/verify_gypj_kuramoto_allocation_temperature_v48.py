"""Independent selection and vector replay for V48 train-time calibration."""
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
from rebuttal import run_gypj_kuramoto_allocation_temperature_v48 as experiment


def replay(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(experiment.CONFIG.read_text())
    lock = json.loads(experiment.LOCK.read_text())
    selected = json.loads(experiment.SELECTION.read_text())
    quality_path = experiment.HOLDOUT / "label_quality.json"
    quality = json.loads(quality_path.read_text())
    labels = experiment.HOLDOUT / "labels.npz"
    summary_path = experiment.EVALUATION / "summary.json"
    summary = json.loads(summary_path.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (lock["status"] != "LOCKED_GYPJ_KURAMOTO_ALLOC_TEMPERATURE_V48" or
            selected["status"] != "PASS_GYPJ_KURAMOTO_V48_VALIDATION_SELECTION_HOLDOUT_UNREAD" or
            summary["status"] != "GYPJ_KURAMOTO_V48_TRAIN_TIME_ALLOC_CALIBRATION_EVALUATED" or
            lock["source_hashes"]["config"] != sha(experiment.CONFIG) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            selected["source_hashes"]["lock"] != sha(experiment.LOCK) or
            quality["lock_sha256"] != sha(experiment.LOCK) or
            quality["selection_sha256"] != sha(experiment.SELECTION) or
            quality["labels_sha256"] != sha(labels) or
            any(quality["exact_input_overlaps"].values()) or
            summary["source_hashes"]["selection"] != sha(experiment.SELECTION) or
            summary["source_hashes"]["labels"] != sha(labels) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("V48 source or selection chain differs")
    if len(selected["rows"]) != 27:
        raise ValueError("V48 candidate grid incomplete")
    val = raw["val"].astype(int)
    xv = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32))
    yv = torch.as_tensor(((raw["z"][val] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32))
    torch.set_num_threads(8)
    validation_rows = []
    expected_candidates = {(r["arm"], r["index"], r["seed"]): r for r in selected["rows"]}
    if len(expected_candidates) != 27:
        raise ValueError("V48 candidate duplicate")
    for arm in experiment.ARMS:
        for index in range(3):
            for seed in cfg["seeds"]:
                net, metrics, file = experiment.checkpoint(arm, index, seed, raw)
                net.float().eval()
                with torch.no_grad():
                    score = float(np.mean([((net(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                           for i in range(0, len(xv), 256)]))
                expected = expected_candidates[(arm, index, seed)]
                if (abs(score - expected["best_validation_mse"]) > 2e-8 or
                        expected["checkpoint_sha256"] != sha(file) or
                        metrics["test_or_holdout_used_for_selection"]):
                    raise ValueError(f"V48 validation replay differs: {arm}/{index}/{seed}")
                validation_rows.append({"arm": arm, "index": index, "seed": seed,
                                        "validation_mse": score, "checkpoint_sha256": sha(file)})
    selected_indices = {}
    for arm in experiment.ARMS:
        means = [statistics.mean(r["validation_mse"] for r in validation_rows
                                 if r["arm"] == arm and r["index"] == index)
                 for index in range(3)]
        selected_indices[arm] = min(range(3), key=lambda index: (means[index], index))
    if selected_indices != selected["selected_index"] or selected_indices != summary["selected_index"]:
        raise ValueError("V48 validation choice differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system("kuramoto64")
    expected_rows = {(r["arm"], r["seed"]): r for r in summary["rows"]}
    if len(expected_rows) != 12:
        raise ValueError("V48 holdout matrix incomplete")
    rows = []
    for seed in cfg["seeds"]:
        for arm in ("original", *experiment.ARMS):
            if arm == "original":
                net, metrics, file = experiment.prior.checkpoint("original", seed, raw)
            else:
                net, metrics, file = experiment.checkpoint(arm, selected_indices[arm], seed, raw)
            vector = experiment.EVALUATION / arm / str(seed) / "vectors.npz"
            expected = expected_rows[(arm, seed)]
            if expected["checkpoint_sha256"] != sha(file) or expected["vectors_sha256"] != sha(vector):
                raise ValueError(f"V48 checkpoint/vector changed: {arm}/{seed}")
            with np.load(vector, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            if prediction.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("V48 vector shape differs")
            spots = [0, len(q) // 2, len(q) - 1]
            net.double().eval()
            with torch.no_grad():
                fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                      float(np.max(np.abs(state - (prediction * raw["z_scale"] + raw["z_mean"])))),
                      max(abs(float(np.linalg.norm(physics.residual(state[i], q[i])) /
                                        math.sqrt(physics.state_dimension)) - residual[i]) for i in spots)]
            mse, residual_mean = float(np.mean((prediction - y) ** 2)), float(residual.mean())
            if (max(errors) > 2e-8 or abs(mse - expected["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"V48 holdout replay differs: {arm}/{seed}")
            rows.append({"arm": arm, "seed": seed, "mse": mse,
                         "residual": residual_mean, "replay_max_error": max(errors)})
    modes = ("original", *experiment.ARMS)
    means = {arm: {metric: statistics.mean(row[metric] for row in rows if row["arm"] == arm)
                   for metric in ("mse", "residual")} for arm in modes}
    wins = {other: {metric: sum(
        next(row for row in rows if row["arm"] == "physical" and row["seed"] == seed)[metric] <
        next(row for row in rows if row["arm"] == other and row["seed"] == seed)[metric]
        for seed in cfg["seeds"]) for metric in ("mse", "residual")}
        for other in modes if other != "physical"}
    if wins != summary["physical_win_counts"] or any(
        abs(means[arm][metric] - summary["means"][arm][metric]) > 1e-12
        for arm in modes for metric in ("mse", "residual")):
        raise ValueError("V48 aggregate differs")
    report = {"status": "PASS_GYPJ_KURAMOTO_V48_SELECTION_AND_HOLDOUT_REPLAY",
              "validation_rows": validation_rows, "selected_index": selected_indices,
              "selected_value": selected["selected_value"], "rows": rows,
              "means": means, "physical_win_counts": wins,
              "source_hashes": {"config": sha(experiment.CONFIG), "lock": sha(experiment.LOCK),
                                "selection": sha(experiment.SELECTION), "labels": sha(labels),
                                "evaluation": sha(summary_path), "verifier": sha(Path(__file__))},
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = replay(args.out.resolve())
    print(json.dumps({key: result[key] for key in ("status", "selected_value", "means", "physical_win_counts")}, indent=2))


if __name__ == "__main__": main()
