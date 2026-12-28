"""Independently replay frozen IEEE FNO predictions and physical residuals."""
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
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.run_gypj_ieee_fno_frozen_v70 import (
    CONFIG, EVAL, HOLDOUT, LOCK, RUN, SYSTEM, VARIANTS, checked, checkpoint,
)


def verify(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg, training_lock = checked()
    model_lock_file = RUN / "holdout_lock.json"
    model_lock = json.loads(model_lock_file.read_text())
    labels = HOLDOUT / "labels.npz"
    quality = json.loads((HOLDOUT / "quality.json").read_text())
    summary_file = EVAL / "summary.json"
    summary = json.loads(summary_file.read_text())
    if (summary["status"] != "GYPJ_IEEE_FNO_V70_ALL_ARMS_EVALUATED" or
            model_lock["status"] != "LOCKED_GYPJ_IEEE_FNO_V70_ALL_MODELS_HOLDOUT_UNREAD" or
            quality["status"] != "PASS_GYPJ_IEEE_FNO_V70_LABELS_UNEVALUATED" or
            len(summary["rows"]) != 9 or len(model_lock["records"]) != 9 or
            quality["source_hashes"]["labels"] != sha(labels) or
            quality["source_hashes"]["model_lock"] != sha(model_lock_file) or
            summary["source_hashes"]["labels"] != sha(labels) or
            summary["source_hashes"]["model_lock"] != sha(model_lock_file) or
            model_lock["config_sha256"] != sha(CONFIG) or
            model_lock["train_lock_sha256"] != sha(LOCK) or
            any(quality["exact_input_overlaps"].values()) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("Frozen IEEE FNO source/holdout lock differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, *_ = system_arrays(SYSTEM)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z[:, raw["retained_output_indices"].astype(int)] -
         raw["z_mean"]) / raw["z_scale"]
    physical = make_system(SYSTEM)
    records = {(row["variant"], row["seed"]): row
               for row in model_lock["records"]}
    original_states = {row["seed"]: row["frozen_backbone_state_sha256"]
                       for row in training_lock["records"]}
    torch.set_num_threads(4)
    checked_rows = []
    for row in summary["rows"]:
        variant, seed = row["variant"], row["seed"]
        net, file, _ = checkpoint(variant, seed, raw)
        vector = EVAL / variant / str(seed) / "vectors.npz"
        if (sha(file) != records[(variant, seed)]["checkpoint_sha256"] or
                sha(file) != row["checkpoint_sha256"] or
                sha(vector) != row["vector_sha256"]):
            raise ValueError(f"Frozen FNO checkpoint/vector differs: {variant}/{seed}")
        backbone = net if variant == "original" else net.backbone
        if state_sha(backbone.state_dict()) != original_states[seed]:
            raise ValueError(f"Frozen FNO backbone changed: {variant}/{seed}")
        with np.load(vector, allow_pickle=False) as saved:
            pred, state, residual = (
                saved[key] for key in
                ("prediction_std", "state", "residual_per_sample"))
        if pred.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError(f"Frozen FNO vector shape differs: {variant}/{seed}")
        net.double().eval()
        spots = [0, len(q) // 2, len(q) - 1]
        with torch.no_grad():
            fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
        expected_state = state_from_prediction(SYSTEM, pred, z, raw)
        errors = [
            float(np.max(np.abs(fresh - pred[spots]))),
            float(np.max(np.abs(state - expected_state))),
            max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                          math.sqrt(physical.state_dimension)) - residual[i])
                for i in spots),
            abs(float(np.mean((pred - y) ** 2)) - row["mse"]),
            abs(float(residual.mean()) - row["residual"]),
        ]
        if max(errors) > 2e-8:
            raise ValueError(f"Frozen FNO numerical replay differs: {variant}/{seed}")
        checked_rows.append({
            "variant": variant, "seed": seed, "mse": row["mse"],
            "residual": row["residual"], "max_replay_error": max(errors),
        })
    means = {variant: {metric: statistics.mean(
        row[metric] for row in checked_rows if row["variant"] == variant)
        for metric in ("mse", "residual")} for variant in VARIANTS}
    wins = {other: {metric: sum(
        next(row[metric] for row in checked_rows
             if row["variant"] == "physical" and row["seed"] == seed) <
        next(row[metric] for row in checked_rows
             if row["variant"] == other and row["seed"] == seed)
        for seed in cfg["seeds"]) for metric in ("mse", "residual")}
        for other in ("original", "rank_matched_random")}
    if (any(abs(means[variant][metric] - summary["means"][variant][metric]) > 1e-12
            for variant in VARIANTS for metric in ("mse", "residual")) or
            wins != summary["physical_wins"]):
        raise ValueError("Frozen FNO aggregate replay differs")
    result = {
        "status": "PASS_GYPJ_IEEE_FNO_FROZEN_V70_ALL_ARM_REPLAY",
        "jobs": len(checked_rows),
        "max_replay_error": max(row["max_replay_error"] for row in checked_rows),
        "means": means, "physical_wins": wins,
        "submitted_final_geometry_gate_certified": False,
        "source_hashes": {
            "config": sha(CONFIG), "train_lock": sha(LOCK),
            "model_lock": sha(model_lock_file), "labels": sha(labels),
            "evaluation": sha(summary_file), "verifier": sha(Path(__file__)),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "means", "physical_wins")}, indent=2))


if __name__ == "__main__":
    main()
