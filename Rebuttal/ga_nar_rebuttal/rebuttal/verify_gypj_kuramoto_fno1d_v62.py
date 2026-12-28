"""Independently replay the numerically repaired Kuramoto FNO-1D plugin."""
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
from rebuttal.run_gypj_kuramoto_fno1d_v62 import (
    CONFIG, EVAL, HOLDOUT, LOCK, ORIGINAL, RUN, checked, model, original,
)


def verify(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg, _ = checked()
    freeze_lock = RUN / "holdout_lock.json"
    summary_file = EVAL / "summary.json"
    summary = json.loads(summary_file.read_text())
    labels = HOLDOUT / "labels.npz"
    quality = json.loads((HOLDOUT / "quality.json").read_text())
    if (summary["status"] != "GYPJ_V62_KURAMOTO_FNO1D_ALL_ARMS_EVALUATED" or
            len(summary["rows"]) != 9 or
            summary["source_hashes"]["holdout_lock"] != sha(freeze_lock) or
            summary["source_hashes"]["labels"] != sha(labels) or
            quality["labels_sha256"] != sha(labels) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V62 source or full result matrix differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, *_ = system_arrays("kuramoto64")
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system("kuramoto64")
    torch.set_num_threads(4)
    rows = []
    for row in summary["rows"]:
        variant, seed = row["variant"], row["seed"]
        if variant == "original":
            net, checkpoint, _ = original(seed)
        else:
            checkpoint = RUN / variant / str(seed) / "checkpoint.pt"
            net = model(variant, seed)
            net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        vector = EVAL / variant / str(seed) / "vectors.npz"
        if (row["checkpoint_sha256"] != sha(checkpoint) or
                row["vector_sha256"] != sha(vector)):
            raise ValueError(f"V62 checkpoint/vector changed: {variant}/{seed}")
        with np.load(vector, allow_pickle=False) as saved:
            pred, state, residual = (saved[k] for k in
                ("prediction_std", "state", "residual_per_sample"))
        if pred.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError("V62 vector shape differs")
        spots = [0, len(q) // 2, len(q) - 1]
        net.double().eval()
        with torch.no_grad():
            fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
        errors = [float(np.max(np.abs(fresh - pred[spots]))),
                  float(np.max(np.abs(state - (pred * raw["z_scale"] + raw["z_mean"])))),
                  max(abs(float(np.linalg.norm(physics.residual(state[i], q[i])) /
                                math.sqrt(physics.state_dimension)) - residual[i]) for i in spots),
                  abs(float(np.mean((pred - y) ** 2)) - row["mse"]),
                  abs(float(residual.mean()) - row["residual"])]
        if max(errors) > 2e-8:
            raise ValueError(f"V62 numeric replay differs: {variant}/{seed}")
        rows.append({"variant": variant, "seed": seed,
                     "mse": float(np.mean((pred - y) ** 2)),
                     "residual": float(residual.mean()),
                     "max_error": max(errors)})
    means = {variant: {metric: statistics.mean(r[metric] for r in rows
                                               if r["variant"] == variant)
                       for metric in ("mse", "residual")}
             for variant in cfg["variants"]}
    wins = {other: {metric: sum(next(r[metric] for r in rows if r["variant"] == "physical" and r["seed"] == seed) <
                                next(r[metric] for r in rows if r["variant"] == other and r["seed"] == seed)
                                for seed in cfg["seeds"])
                    for metric in ("mse", "residual")}
            for other in ("original", "rank_matched_random")}
    if (any(abs(means[v][metric] - summary["means"][v][metric]) > 1e-12
            for v in cfg["variants"] for metric in ("mse", "residual")) or
            wins != summary["physical_wins"]):
        raise ValueError("V62 summary changed")
    result = {"status": "PASS_GYPJ_V62_KURAMOTO_FNO1D_ALL_ARM_REPLAY",
              "jobs": 9, "max_replay_error": max(r["max_error"] for r in rows),
              "means": means, "physical_wins": wins,
              "v58_negative_result_retained": True,
              "v61_numeric_failure_retained": True,
              "submitted_final_method_certified": False,
              "source_hashes": {"config": sha(CONFIG), "training_lock": sha(LOCK),
                                "labels": sha(labels), "evaluation": sha(summary_file),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.out.resolve())
    print(json.dumps({k: result[k] for k in ("status", "jobs", "means", "physical_wins")}, indent=2))


if __name__ == "__main__": main()
