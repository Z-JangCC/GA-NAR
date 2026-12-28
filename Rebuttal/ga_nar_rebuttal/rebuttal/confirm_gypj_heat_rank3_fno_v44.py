"""Second solver holdout for frozen V42 Heat FNO checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_heat_rank3_fno_v42 import CONFIG as TRAIN_CONFIG, LOCK as TRAIN_LOCK, checkpoint

CONFIG = ROOT / "configs/gypj_heat_rank3_fno_confirm_v44.json"
LOCK = ROOT / "configs/gypj_heat_rank3_fno_confirm_locked_v44.json"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_RANK3_FNO_HOLDOUT_V44"
EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_RANK3_FNO_EVAL_V44"


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest() for row in rows}


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = json.loads(CONFIG.read_text())
    replay_path = ROOT / cfg["source_first_holdout_replay"]
    replay = json.loads(replay_path.read_text())
    train_cfg = json.loads(TRAIN_CONFIG.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    if (cfg["status"] != "LOCKED_GYPJ_HEAT_RANK3_FNO_V44_CONFIRMATION_BEFORE_EVALUATION" or
            cfg["source_training_config"] != str(TRAIN_CONFIG.relative_to(ROOT)) or
            cfg["source_training_lock"] != str(TRAIN_LOCK.relative_to(ROOT)) or
            cfg["model_retraining_or_reselection"] or cfg["test_or_holdout_used_for_selection"] or
            replay["status"] != "PASS_GYPJ_HEAT_RANK3_FNO_V42_INDEPENDENT_REPLAY" or
            train_cfg["seeds"] != [0, 1, 2] or
            train_cfg["modes"] != ["original", "physical", "rank_matched_random", "physical_projector_uniform_pi"]):
        raise ValueError("V44 source contract differs")
    records = []
    for seed in train_cfg["seeds"]:
        for variant in train_cfg["modes"]:
            _, metrics, file = checkpoint(variant, seed, raw)
            records.append({"variant": variant, "seed": seed,
                            "checkpoint_sha256": sha(file),
                            "validation_selected_epoch": metrics["best_epoch"]})
    lock = {"status": "LOCKED_GYPJ_HEAT_V44_FROZEN_CHECKPOINTS_HOLDOUT_UNREAD",
            "config": cfg, "records": records,
            "source_hashes": {"config": sha(CONFIG), "train_config": sha(TRAIN_CONFIG),
                              "train_lock": sha(TRAIN_LOCK), "first_holdout_replay": sha(replay_path),
                              "dataset": sha(dataset), "code": sha(Path(__file__))},
            "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def generate():
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    lock = json.loads(LOCK.read_text())
    cfg = lock["config"]
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    if (lock["status"] != "LOCKED_GYPJ_HEAT_V44_FROZEN_CHECKPOINTS_HOLDOUT_UNREAD" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["code"] != sha(Path(__file__))):
        raise ValueError("V44 holdout lock changed")
    q = np.random.default_rng(cfg["seed"]).uniform(-1, 1, (cfg["count"], 16))
    with ProcessPoolExecutor(max_workers=8) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                          [("nonlinear_heat_fem", part) for part in np.array_split(q, 8)])))
    physical = make_system("nonlinear_heat_fem")
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension) for state, parameter in zip(z, q)])
    if (z.shape != (len(q), physical.state_dimension) or not np.isfinite(z).all() or
            residual.max() > cfg["physical_label_residual_max"]):
        raise ValueError("V44 physical labels invalid")
    fresh = row_hashes(q)
    overlap = {key: len(fresh & row_hashes(raw["q"][raw[key].astype(int)]))
               for key in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 16:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V44 input overlap")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "PASS_GYPJ_HEAT_V44_REAL_SOLVER_LABELS_UNEVALUATED",
              "count": len(q), "max_physical_label_residual": float(residual.max()),
              "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
              "lock_sha256": sha(LOCK), "model_evaluation_started": False}
    (HOLDOUT / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate():
    if EVALUATION.exists():
        raise FileExistsError(EVALUATION)
    lock = json.loads(LOCK.read_text())
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    labels = HOLDOUT / "labels.npz"
    if (quality["status"] != "PASS_GYPJ_HEAT_V44_REAL_SOLVER_LABELS_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or quality["lock_sha256"] != sha(LOCK) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V44 label provenance differs")
    raw, _, _, _, _, _, _, _ = system_arrays("nonlinear_heat_fem")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("nonlinear_heat_fem")
    rows = []
    expected = {(r["variant"], r["seed"]): r for r in lock["records"]}
    for seed in (0, 1, 2):
        for variant in ("original", "physical", "rank_matched_random", "physical_projector_uniform_pi"):
            net, metrics, file = checkpoint(variant, seed, raw)
            if sha(file) != expected[(variant, seed)]["checkpoint_sha256"]:
                raise ValueError("V44 frozen checkpoint changed")
            with torch.no_grad():
                pred = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                       for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = pred * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([np.linalg.norm(physical.residual(value, parameter)) /
                                   math.sqrt(physical.state_dimension) for value, parameter in zip(state, q)])
            folder = EVALUATION / variant / str(seed)
            folder.mkdir(parents=True)
            vectors = folder / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=pred, physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"variant": variant, "seed": seed,
                         "standardized_mse": float(np.mean((pred - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "parameters": metrics["trainable_parameters"],
                         "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)})
    means = {mode: {"mse": statistics.mean(row["standardized_mse"] for row in rows if row["variant"] == mode),
                    "residual": statistics.mean(row["physical_residual_mean"] for row in rows if row["variant"] == mode)}
             for mode in ("original", "physical", "rank_matched_random", "physical_projector_uniform_pi")}
    wins = {mode: {metric: sum(
        next(row for row in rows if row["variant"] == "physical" and row["seed"] == seed)[field] <
        next(row for row in rows if row["variant"] == mode and row["seed"] == seed)[field]
        for seed in (0, 1, 2)) for metric, field in
        (("mse", "standardized_mse"), ("residual", "physical_residual_mean"))}
        for mode in ("original", "rank_matched_random", "physical_projector_uniform_pi")}
    report = {"status": "GYPJ_HEAT_RANK3_FNO_V44_FROZEN_CONFIRMATION_EVALUATED",
              "rows": rows, "means": means, "physical_win_counts": wins,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "labels": sha(labels),
                                "label_quality": sha(HOLDOUT / "label_quality.json"),
                                "code": sha(Path(__file__))}}
    (EVALUATION / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--phase", choices=("prepare", "generate", "evaluate"), required=True)
    args = parser.parse_args()
    result = {"prepare": prepare, "generate": generate, "evaluate": evaluate}[args.phase]()
    print(json.dumps({key: result[key] for key in ("status", "count", "means", "physical_win_counts") if key in result}, indent=2))


if __name__ == "__main__": main()
