"""Prelocked second state-first holdout for frozen V53 centered-pi models."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal import run_gypj_kuramoto_centered_pi_v53 as training

CONFIG = ROOT / "configs/gypj_kuramoto_centered_pi_confirm_v54.json"
LOCK = ROOT / "configs/gypj_kuramoto_centered_pi_confirm_locked_v54.json"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_CENTERED_PI_HOLDOUT_V54"
EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_CENTERED_PI_EVAL_V54"
MODES = ("original", *training.VARIANTS)


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest() for row in rows}


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = json.loads(CONFIG.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (cfg["status"] != "LOCKED_GYPJ_CENTERED_PI_V54_CONFIRMATION_BEFORE_V53_OUTCOMES" or
            cfg["source_v53_config"] != str(training.CONFIG.relative_to(ROOT)) or
            cfg["source_v53_lock"] != str(training.LOCK.relative_to(ROOT)) or
            cfg["seed"] != 2026111054 or cfg["count"] != 1000 or
            not cfg["all_arms_and_seeds_required"] or cfg["model_retraining_or_reselection"] or
            cfg["test_or_holdout_used_for_selection"]):
        raise ValueError("V54 confirmation protocol differs")
    source_lock = json.loads(training.LOCK.read_text())
    if (source_lock["status"] != "LOCKED_GYPJ_KURAMOTO_CENTERED_PI_V53" or
            source_lock["source_hashes"]["dataset"] != sha(dataset)):
        raise ValueError("V53 training lock differs")
    records = []
    for seed in (0, 1, 2):
        for variant in MODES:
            _, metrics, checkpoint = training.checkpoint(variant, seed, raw)
            records.append({"variant": variant, "seed": seed,
                            "checkpoint_sha256": sha(checkpoint),
                            "validation_selected_epoch": metrics["best_epoch"]})
    result = {"status": "LOCKED_GYPJ_CENTERED_PI_V54_FROZEN_MODELS_HOLDOUT_UNREAD",
              "config": cfg, "records": records,
              "source_hashes": {"config": sha(CONFIG), "v53_config": sha(training.CONFIG),
                                "v53_lock": sha(training.LOCK), "dataset": sha(dataset),
                                "code": sha(Path(__file__))},
              "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(result, indent=2) + "\n")
    return result


def generate():
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    lock = json.loads(LOCK.read_text()); cfg = lock["config"]
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (lock["status"] != "LOCKED_GYPJ_CENTERED_PI_V54_FROZEN_MODELS_HOLDOUT_UNREAD" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["code"] != sha(Path(__file__))):
        raise ValueError("V54 confirmation lock changed")
    physical = make_system("kuramoto64")
    z = np.random.default_rng(cfg["seed"]).uniform(-.3, .3, (cfg["count"], 63))
    q = np.asarray([physical.parameter_from_state(state) for state in z])
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension) for state, parameter in zip(z, q)])
    if q.shape != z.shape or not np.isfinite(q).all() or residual.max() > cfg["physical_label_residual_max"]:
        raise ValueError("V54 physical labels invalid")
    fresh = row_hashes(q)
    overlap = {key: len(fresh & row_hashes(raw["q"][raw[key].astype(int)]))
               for key in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 63:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V54 holdout exact-input overlap")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    quality = {"status": "PASS_GYPJ_CENTERED_PI_V54_SOLVER_LABELS_UNEVALUATED",
               "count": len(q), "max_physical_label_residual": float(residual.max()),
               "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
               "lock_sha256": sha(LOCK), "model_evaluation_started": False}
    (HOLDOUT / "label_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def evaluate():
    if EVALUATION.exists():
        raise FileExistsError(EVALUATION)
    lock = json.loads(LOCK.read_text())
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    labels = HOLDOUT / "labels.npz"
    if (quality["status"] != "PASS_GYPJ_CENTERED_PI_V54_SOLVER_LABELS_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or quality["lock_sha256"] != sha(LOCK) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V54 label provenance differs")
    raw, _, _, _, _, _, _, _ = system_arrays("kuramoto64")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system("kuramoto64")
    frozen = {(r["variant"], r["seed"]): r for r in lock["records"]}
    rows = []
    for seed in (0, 1, 2):
        for variant in MODES:
            net, metrics, checkpoint = training.checkpoint(variant, seed, raw)
            if sha(checkpoint) != frozen[(variant, seed)]["checkpoint_sha256"]:
                raise ValueError("V54 frozen checkpoint differs")
            with torch.no_grad():
                prediction = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = prediction * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([np.linalg.norm(physics.residual(value, parameter)) /
                                   math.sqrt(physics.state_dimension) for value, parameter in zip(state, q)])
            folder = EVALUATION / variant / str(seed)
            folder.mkdir(parents=True)
            vectors = folder / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction, physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"variant": variant, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors)})
    means = {mode: {metric: statistics.mean(r[field] for r in rows if r["variant"] == mode)
                    for metric, field in (("mse", "standardized_mse"),
                                          ("residual", "physical_residual_mean"))} for mode in MODES}
    wins = {other: {metric: sum(
        next(r for r in rows if r["variant"] == "physical" and r["seed"] == seed)[field] <
        next(r for r in rows if r["variant"] == other and r["seed"] == seed)[field]
        for seed in (0, 1, 2)) for metric, field in
        (("mse", "standardized_mse"), ("residual", "physical_residual_mean"))}
        for other in MODES if other != "physical"}
    result = {"status": "GYPJ_CENTERED_PI_V54_FROZEN_CONFIRMATION_EVALUATED",
              "rows": rows, "means": means, "physical_win_counts": wins,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "labels": sha(labels),
                                "label_quality": sha(HOLDOUT / "label_quality.json"),
                                "code": sha(Path(__file__))}}
    (EVALUATION / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--phase", choices=("prepare", "generate", "evaluate"), required=True)
    args = parser.parse_args()
    result = {"prepare": prepare, "generate": generate, "evaluate": evaluate}[args.phase]()
    print(json.dumps({key: result[key] for key in ("status", "count", "means", "physical_win_counts") if key in result}, indent=2))


if __name__ == "__main__": main()
