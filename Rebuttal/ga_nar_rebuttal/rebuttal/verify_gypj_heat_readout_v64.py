"""Replay the Heat DeepONet readout repair and selected-identity result."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_heat_readout_v64 import CONFIG, EVAL, HOLDOUT, LOCK, RUN, checked, network


def verify(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg, _ = checked()
    lock = RUN / "holdout_lock.json"
    summary_file = EVAL / "summary.json"
    summary = json.loads(summary_file.read_text())
    quality = json.loads((HOLDOUT / "quality.json").read_text())
    labels = HOLDOUT / "labels.npz"
    if (summary["status"] != "GYPJ_V64_HEAT_READOUT_ALL_ARMS_EVALUATED" or
            summary["source_hashes"]["holdout_lock"] != sha(lock) or
            summary["source_hashes"]["labels"] != sha(labels) or
            quality["labels_sha256"] != sha(labels) or
            any(quality["exact_input_overlaps"].values()) or
            len(summary["rows"]) != 9):
        raise ValueError("V64 source or result matrix differs")
    with np.load(labels, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    raw, *_ = system_arrays("nonlinear_heat_fem")
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("nonlinear_heat_fem")
    torch.set_num_threads(4)
    max_error = 0.0
    for row in summary["rows"]:
        variant, seed = row["variant"], row["seed"]
        file = RUN / variant / str(seed) / "checkpoint.pt"
        metrics = json.loads((file.parent / "metrics.json").read_text())
        vector = EVAL / variant / str(seed) / "vectors.npz"
        if (metrics["source_hashes"]["checkpoint"] != sha(file) or
                row["checkpoint_sha256"] != sha(file) or
                row["vector_sha256"] != sha(vector)):
            raise ValueError(f"V64 checkpoint changed: {variant}/{seed}")
        net = network(variant, seed)
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        net.double().eval()
        with np.load(vector, allow_pickle=False) as data:
            pred, state, residual = (data[k] for k in
                ("prediction_std", "state", "residual_per_sample"))
        spots = [0, len(q) // 2, len(q) - 1]
        with torch.no_grad():
            fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
        errors = [float(np.max(np.abs(fresh - pred[spots]))),
                  float(np.max(np.abs(state - (pred * raw["z_scale"] + raw["z_mean"])))),
                  max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                math.sqrt(physical.state_dimension)) - residual[i]) for i in spots),
                  abs(float(np.mean((pred - y) ** 2)) - row["mse"]),
                  abs(float(residual.mean()) - row["residual"])]
        if max(errors) > 2e-8:
            raise ValueError(f"V64 replay mismatch: {variant}/{seed}")
        max_error = max(max_error, *errors)
    group = {(row["variant"], row["seed"]): row for row in summary["rows"]}
    wins = {other: {metric: sum(group[("physical", seed)][metric] <
                                group[(other, seed)][metric] for seed in cfg["seeds"])
                    for metric in ("mse", "residual")}
            for other in ("original", "rank_matched_random")}
    if wins != summary["physical_wins"]:
        raise ValueError("V64 paired win counts differ")
    result = {"status": "PASS_GYPJ_V64_HEAT_ALL_ARM_REPLAY",
              "jobs": 9, "physical_wins": wins,
              "max_replay_error": max_error,
              "means": summary["means"],
              "source_hashes": {"config": sha(CONFIG), "training_lock": sha(LOCK),
                                "holdout": sha(labels), "evaluation": sha(summary_file),
                                "verifier": sha(Path(__file__))},
              "submitted_final_method_certified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.out.resolve())
    print(json.dumps({k: result[k] for k in ("status", "jobs", "max_replay_error")}, indent=2))


if __name__ == "__main__": main()
