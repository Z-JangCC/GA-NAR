"""Independently replay the complete four-arm V52 Kuramoto holdout."""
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
from rebuttal.run_gypj_kuramoto_channel_normalized_v52 import (
    CONFIG, EVALUATION, HOLDOUT, LOCK, checkpoint,
)


def replay(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg = json.loads(CONFIG.read_text())
    lock = json.loads(LOCK.read_text())
    summary_path = EVALUATION / "summary.json"
    summary = json.loads(summary_path.read_text())
    labels = HOLDOUT / "labels.npz"
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (summary["status"] != "GYPJ_KURAMOTO_RANK1_V52_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            summary["source_hashes"]["labels"] != sha(labels) or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            quality["labels_sha256"] != sha(labels) or
            any(quality["exact_input_overlaps"].values()) or
            summary["test_or_holdout_used_for_selection"] or
            summary["submitted_appendix_j_certified"]):
        raise ValueError("V52 evidence chain differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system("kuramoto64")
    rows = []
    expected_rows = {(r["variant"], r["seed"]): r for r in summary["rows"]}
    if len(expected_rows) != 12:
        raise ValueError("V52 must report every original/physical/random/uniform seed")
    for seed in cfg["seeds"]:
        for variant in cfg["modes"]:
            expected = expected_rows[(variant, seed)]
            net, metrics, path = checkpoint(variant, seed, raw)
            vector = EVALUATION / variant / str(seed) / "vectors.npz"
            if (expected["checkpoint_sha256"] != sha(path) or
                    expected["vectors_sha256"] != sha(vector) or
                    expected["trainable_parameters"] != metrics["trainable_parameters"]):
                raise ValueError("V52 checkpoint or vector hash differs")
            if variant != "original" and (metrics["manifest_sha256"] != sha(LOCK) or
                                          metrics["epochs_completed"] > cfg["epochs"]):
                raise ValueError("V52 adapter training budget differs")
            with np.load(vector, allow_pickle=False) as saved:
                prediction, state, residual = (saved[key] for key in
                                               ("prediction_std", "physical_prediction", "residual_per_sample"))
            if prediction.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("V52 vector shape differs")
            spots = [0, len(q) // 2, len(q) - 1]
            with torch.no_grad():
                fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                      float(np.max(np.abs(state - (prediction * raw["z_scale"] + raw["z_mean"])))),
                      max(abs(float(np.linalg.norm(physics.residual(state[i], q[i])) /
                                        math.sqrt(physics.state_dimension)) - residual[i]) for i in spots)]
            mse, residual_mean = float(np.mean((prediction - y) ** 2)), float(residual.mean())
            if (max(errors) > 2e-8 or abs(mse - expected["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"V52 prediction or metric mismatch: {variant}/{seed}")
            rows.append({"variant": variant, "seed": seed, "mse": mse,
                         "residual": residual_mean, "replay_max_error": max(errors),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "total_parameters": sum(p.numel() for p in net.parameters()),
                         "reported_total_parameters": metrics.get("total_parameters")})
    by_variant = {name: [r for r in rows if r["variant"] == name] for name in cfg["modes"]}
    means = {name: {"mse": statistics.mean(r["mse"] for r in part),
                    "residual": statistics.mean(r["residual"] for r in part)}
             for name, part in by_variant.items()}
    wins = {}
    for other in ("original", "rank_matched_random", "physical_projector_uniform_pi"):
        wins[other] = {metric: sum(
            next(r for r in rows if r["variant"] == "physical" and r["seed"] == seed)[metric] <
            next(r for r in rows if r["variant"] == other and r["seed"] == seed)[metric]
            for seed in cfg["seeds"]) for metric in ("mse", "residual")}
    adapter_rows = [r for r in rows if r["variant"] != "original"]
    if (len({r["trainable_parameters"] for r in adapter_rows}) != 1 or
            len({r["total_parameters"] for r in adapter_rows}) != 1):
        raise ValueError("V52 adapter capacities differ")
    report = {"status": "PASS_GYPJ_KURAMOTO_RANK1_V52_INDEPENDENT_REPLAY",
              "rows": rows, "means": means, "physical_win_counts": wins,
              "capacity_note": "Total includes the frozen PM anchor; original has 239660 trainable parameters before freezing, and each plugin trains 45847 adapter parameters. Evaluation-summary original total_parameters is a trainable-only field; these replay counts are authoritative for full deployed model size.",
              "all_modes_and_seeds_reported": True,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "labels": sha(labels), "evaluation": sha(summary_path),
                                "verifier": sha(Path(__file__))},
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = replay(args.out.resolve())
    print(json.dumps({k: result[k] for k in ("status", "means", "physical_win_counts")}, indent=2))


if __name__ == "__main__": main()
