"""Replay frozen V42 FNO vectors and physics on the V44 holdout."""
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
from rebuttal.confirm_gypj_heat_rank3_fno_v44 import CONFIG, LOCK, HOLDOUT, EVALUATION, checkpoint


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_text())
    lock = json.loads(LOCK.read_text())
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    summary_path = EVALUATION / "summary.json"
    summary = json.loads(summary_path.read_text())
    labels = HOLDOUT / "labels.npz"
    if (summary["status"] != "GYPJ_HEAT_RANK3_FNO_V44_FROZEN_CONFIRMATION_EVALUATED" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            summary["source_hashes"]["labels"] != sha(labels) or
            quality["lock_sha256"] != sha(LOCK) or
            quality["labels_sha256"] != sha(labels) or
            any(quality["exact_input_overlaps"].values()) or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            config["model_retraining_or_reselection"] or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("V44 source or holdout chain differs")
    raw, _, _, _, _, _, _, _ = system_arrays("nonlinear_heat_fem")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("nonlinear_heat_fem")
    rows = []
    expected = {(r["variant"], r["seed"]): r for r in summary["rows"]}
    frozen = {(r["variant"], r["seed"]): r for r in lock["records"]}
    if len(expected) != 12 or len(frozen) != 12:
        raise ValueError("V44 incomplete four-arm matrix")
    torch.set_num_threads(8)
    for seed in (0, 1, 2):
        for variant in ("original", "physical", "rank_matched_random", "physical_projector_uniform_pi"):
            row = expected[(variant, seed)]
            net, metrics, file = checkpoint(variant, seed, raw)
            vector = EVALUATION / variant / str(seed) / "vectors.npz"
            if (row["checkpoint_sha256"] != sha(file) or
                    frozen[(variant, seed)]["checkpoint_sha256"] != sha(file) or
                    row["vectors_sha256"] != sha(vector)):
                raise ValueError("V44 model or vector hash differs")
            with np.load(vector, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            if prediction.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("V44 vector shape differs")
            spots = [0, len(q) // 2, len(q) - 1]
            with torch.no_grad():
                fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                      float(np.max(np.abs(state - (prediction * raw["z_scale"] + raw["z_mean"])))),
                      max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                        math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)]
            mse, residual_mean = float(np.mean((prediction - y) ** 2)), float(residual.mean())
            if (max(errors) > 2e-8 or abs(mse - row["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - row["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"V44 replay differs: {variant}/{seed}")
            rows.append({"seed": seed, "variant": variant, "mse": mse,
                         "residual": residual_mean, "max_replay_error": max(errors)})
    modes = ("original", "physical", "rank_matched_random", "physical_projector_uniform_pi")
    means = {mode: {metric: statistics.mean(r[metric] for r in rows if r["variant"] == mode)
                    for metric in ("mse", "residual")} for mode in modes}
    wins = {other: {metric: sum(
        next(r for r in rows if r["variant"] == "physical" and r["seed"] == seed)[metric] <
        next(r for r in rows if r["variant"] == other and r["seed"] == seed)[metric]
        for seed in (0, 1, 2)) for metric in ("mse", "residual")}
        for other in modes if other != "physical"}
    if any(abs(means[m][key] - summary["means"][m][key]) > 1e-12
           for m in modes for key in ("mse", "residual")) or wins != summary["physical_win_counts"]:
        raise ValueError("V44 summary or win counts differ")
    result = {"status": "PASS_GYPJ_HEAT_RANK3_FNO_V44_INDEPENDENT_CONFIRMATION_REPLAY",
              "rows": rows, "means": means, "physical_win_counts": wins,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "labels": sha(labels), "evaluation": sha(summary_path),
                                "verifier": sha(Path(__file__))},
              "same_frozen_v42_models": True,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.out.resolve())
    print(json.dumps({k: result[k] for k in ("status", "means", "physical_win_counts")}, indent=2))


if __name__ == "__main__": main()
