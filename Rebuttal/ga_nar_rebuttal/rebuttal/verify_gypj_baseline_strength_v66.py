"""Replay V66 stronger-baseline holdouts, checkpoints and raw residuals."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.confirm_gypj_three_system_v56 import state_from_prediction
from rebuttal.evaluate_gypj_baseline_strength_v66 import (
    CONFIG, EVAL_ROOT, HOLDOUT_ROOT, LOCK_ROOT, checkpoint, locked,
)
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays


def verify(system: str, output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg, model_lock = locked(system)
    summary_file = EVAL_ROOT / system / "summary.json"
    summary = json.loads(summary_file.read_text())
    labels = HOLDOUT_ROOT / system / "labels.npz"
    quality = json.loads((labels.parent / "quality.json").read_text())
    if (summary["status"] != "GYPJ_V66_STRONGER_BASELINE_ALL_ARMS_EVALUATED" or
            summary["system"] != system or len(summary["rows"]) != 9 or
            summary["source_hashes"]["labels"] != sha(labels) or
            summary["source_hashes"]["model_lock"] !=
            sha(LOCK_ROOT / system / "manifest.json") or
            quality["source_hashes"]["labels"] != sha(labels) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError(f"V66 source or full nine-arm evaluation differs: {system}")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, *_ = system_arrays(system)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = ((z[:, raw["retained_output_indices"].astype(int)]
          if system == "ieee118_acpf" else z) - raw["z_mean"]) / raw["z_scale"]
    physical = make_system(system)
    frozen = {(row["variant"], row["seed"]): row for row in model_lock["records"]}
    torch.set_num_threads(4)
    rows = []
    for row in summary["rows"]:
        variant, seed = row["variant"], row["seed"]
        net, file, _ = checkpoint(system, model_lock["family"], variant, seed, raw)
        vector = EVAL_ROOT / system / variant / str(seed) / "vectors.npz"
        if (sha(file) != frozen[(variant, seed)]["checkpoint_sha256"] or
                sha(file) != row["checkpoint_sha256"] or
                sha(vector) != row["vector_sha256"]):
            raise ValueError(f"V66 frozen checkpoint/vector changed: {system}/{variant}/{seed}")
        with np.load(vector, allow_pickle=False) as saved:
            pred, state, residual = (saved[key] for key in
                ("prediction_std", "state", "residual_per_sample"))
        if pred.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError(f"V66 vector shape differs: {system}/{variant}/{seed}")
        net.double().eval()
        spots = [0, len(q) // 2, len(q) - 1]
        with torch.no_grad():
            fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
        expected_state = state_from_prediction(system, pred, z, raw)
        errors = [float(np.max(np.abs(fresh - pred[spots]))),
                  float(np.max(np.abs(state - expected_state))),
                  max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                math.sqrt(physical.state_dimension)) - residual[i]) for i in spots),
                  abs(float(np.mean((pred - y) ** 2)) - row["mse"]),
                  abs(float(residual.mean()) - row["residual"])]
        if max(errors) > 2e-8:
            raise ValueError(f"V66 numerical replay differs: {system}/{variant}/{seed}")
        rows.append({"variant": variant, "seed": seed,
                     "mse": float(np.mean((pred - y) ** 2)),
                     "residual": float(residual.mean()),
                     "max_replay_error": max(errors)})
    means = {variant: {metric: statistics.mean(row[metric] for row in rows
                                               if row["variant"] == variant)
                       for metric in ("mse", "residual")}
             for variant in cfg["variants"]}
    wins = {other: {metric: sum(next(row[metric] for row in rows
                                    if row["variant"] == "physical" and row["seed"] == seed) <
                                next(row[metric] for row in rows
                                     if row["variant"] == other and row["seed"] == seed)
                                for seed in cfg["seeds"])
                    for metric in ("mse", "residual")}
            for other in ("original", "rank_matched_random")}
    if (any(abs(means[variant][metric] - summary["means"][variant][metric]) > 1e-12
            for variant in cfg["variants"] for metric in ("mse", "residual")) or
            wins != summary["physical_wins"]):
        raise ValueError(f"V66 aggregate replay differs: {system}")
    result = {"status": "PASS_GYPJ_V66_STRONGER_BASELINE_ALL_ARM_REPLAY",
              "system": system, "family": model_lock["family"], "jobs": len(rows),
              "max_replay_error": max(row["max_replay_error"] for row in rows),
              "means": means, "physical_wins": wins,
              "new_original_validation_better_than_old":
                  model_lock["new_original_mean_validation_mse"] <
                  model_lock["old_original_mean_validation_mse"],
              "test_or_holdout_used_for_selection": False,
              "submitted_final_geometry_gate_certified": False,
              "source_hashes": {"config": sha(CONFIG),
                                "model_lock": sha(LOCK_ROOT / system / "manifest.json"),
                                "labels": sha(labels),
                                "evaluation": sha(summary_file),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.system, args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "jobs", "means", "physical_wins")}, indent=2))


if __name__ == "__main__":
    main()
