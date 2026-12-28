"""Equal-grid validation-only pi calibration of frozen Kuramoto V43 plugins."""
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
from rebuttal.run_gypj_kuramoto_rank1_deeponet_v43 import checkpoint

CONFIG = ROOT / "configs/gypj_kuramoto_pi_calibration_v47.json"
LOCK = ROOT / "configs/gypj_kuramoto_pi_calibration_locked_v47.json"
SCAN = ROOT / "audits/gypj_kuramoto_pi_calibration_v47_validation_scan.json"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_PI_CALIBRATION_HOLDOUT_V47"
EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_PI_CALIBRATION_EVAL_V47"


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest() for row in rows}


def calibrated_forward(net, x, alpha):
    original = net.modulator.prepare
    def prepare(value):
        dominant, complement, auxiliary = original(value)
        return dominant, complement, {**auxiliary, "pi": alpha * auxiliary["pi"] + (1 - alpha) * .5}
    net.modulator.prepare = prepare
    try:
        return net(x)
    finally:
        net.modulator.prepare = original


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = json.loads(CONFIG.read_text())
    expected = ROOT / cfg["source_training_replay"]
    replay = json.loads(expected.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (cfg["status"] != "LOCKED_GYPJ_KURAMOTO_PI_CALIBRATION_V47_BEFORE_VALIDATION_SCAN" or
            cfg["modes"] != ["physical", "rank_matched_random", "physical_projector_uniform_pi"] or
            cfg["seeds"] != [0, 1, 2] or cfg["pi_blend_grid"] != [0., .25, .5, .75, 1.] or
            cfg["model_retraining_or_checkpoint_reselection"] or cfg["test_or_holdout_used_for_selection"] or
            replay["status"] != "PASS_GYPJ_KURAMOTO_RANK1_V43_INDEPENDENT_REPLAY"):
        raise ValueError("V47 calibration source differs")
    checkpoints = []
    for mode in cfg["modes"]:
        for seed in cfg["seeds"]:
            _, metrics, file = checkpoint(mode, seed, raw)
            checkpoints.append({"mode": mode, "seed": seed,
                                "checkpoint_sha256": sha(file),
                                "best_epoch": metrics["best_epoch"]})
    result = {"status": "LOCKED_GYPJ_KURAMOTO_PI_V47_GRID_HOLDOUT_UNREAD",
              "config": cfg, "checkpoints": checkpoints,
              "source_hashes": {"config": sha(CONFIG),
                                "training_config": sha(ROOT / cfg["source_training_config"]),
                                "training_lock": sha(ROOT / cfg["source_training_lock"]),
                                "source_replay": sha(expected), "dataset": sha(dataset),
                                "runner": sha(Path(__file__))},
              "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(result, indent=2) + "\n")
    return result


def scan():
    if SCAN.exists():
        raise FileExistsError(SCAN)
    lock = json.loads(LOCK.read_text())
    cfg = lock["config"]
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (lock["status"] != "LOCKED_GYPJ_KURAMOTO_PI_V47_GRID_HOLDOUT_UNREAD" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["runner"] != sha(Path(__file__))):
        raise ValueError("V47 scan lock differs")
    val = raw["val"].astype(int)
    x = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32))
    y = torch.as_tensor(((raw["z"][val] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32))
    torch.set_num_threads(8)
    rows = []
    for mode in cfg["modes"]:
        for seed in cfg["seeds"]:
            net, _, file = checkpoint(mode, seed, raw)
            net.float().eval()
            frozen, = (item for item in lock["checkpoints"] if item["mode"] == mode and item["seed"] == seed)
            if frozen["checkpoint_sha256"] != sha(file):
                raise ValueError("V47 frozen checkpoint changed")
            for alpha in cfg["pi_blend_grid"]:
                with torch.no_grad():
                    score = float(np.mean([((calibrated_forward(net, x[i:i+256], alpha) - y[i:i+256]).square().mean().item())
                                           for i in range(0, len(x), 256)]))
                rows.append({"mode": mode, "seed": seed, "alpha": alpha,
                             "validation_mse": score, "checkpoint_sha256": sha(file)})
    selected = {}
    for mode in cfg["modes"]:
        scores = {alpha: statistics.mean(row["validation_mse"] for row in rows
                                         if row["mode"] == mode and row["alpha"] == alpha)
                  for alpha in cfg["pi_blend_grid"]}
        selected[mode] = min(scores, key=lambda alpha: (scores[alpha], alpha))
    report = {"status": "PASS_GYPJ_KURAMOTO_PI_V47_VALIDATION_SCAN_HOLDOUT_UNREAD",
              "rows": rows, "selected_alpha": selected,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"lock": sha(LOCK), "config": sha(CONFIG),
                                "dataset": sha(dataset), "scanner": sha(Path(__file__))}}
    SCAN.write_text(json.dumps(report, indent=2) + "\n")
    return report


def generate():
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    lock = json.loads(LOCK.read_text())
    cfg = lock["config"]
    scan_report = json.loads(SCAN.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (scan_report["status"] != "PASS_GYPJ_KURAMOTO_PI_V47_VALIDATION_SCAN_HOLDOUT_UNREAD" or
            scan_report["source_hashes"]["lock"] != sha(LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset)):
        raise ValueError("V47 confirmation sources differ")
    physics = make_system("kuramoto64")
    z = np.random.default_rng(cfg["holdout_seed"]).uniform(-.3, .3, (cfg["holdout_count"], 63))
    q = np.asarray([physics.parameter_from_state(state) for state in z])
    residual = np.asarray([np.linalg.norm(physics.residual(state, parameter)) /
                           math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
    if q.shape != z.shape or not np.isfinite(q).all() or residual.max() > cfg["holdout_max_physical_residual"]:
        raise ValueError("V47 new physical labels invalid")
    fresh = row_hashes(q)
    overlap = {key: len(fresh & row_hashes(raw["q"][raw[key].astype(int)])) for key in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 63:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V47 exact input overlap")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "PASS_GYPJ_KURAMOTO_PI_V47_REAL_SOLVER_HOLDOUT_UNEVALUATED",
              "count": len(q), "max_physical_label_residual": float(residual.max()),
              "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
              "lock_sha256": sha(LOCK), "validation_scan_sha256": sha(SCAN),
              "model_evaluation_started": False}
    (HOLDOUT / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate():
    if EVALUATION.exists():
        raise FileExistsError(EVALUATION)
    lock = json.loads(LOCK.read_text()); cfg = lock["config"]
    scan_report = json.loads(SCAN.read_text())
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    labels = HOLDOUT / "labels.npz"
    if (quality["status"] != "PASS_GYPJ_KURAMOTO_PI_V47_REAL_SOLVER_HOLDOUT_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or quality["lock_sha256"] != sha(LOCK) or
            quality["validation_scan_sha256"] != sha(SCAN) or any(quality["exact_input_overlaps"].values())):
        raise ValueError("V47 holdout chain differs")
    raw, _, _, _, _, _, _, _ = system_arrays("kuramoto64")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system("kuramoto64")
    rows = []
    for seed in cfg["seeds"]:
        for mode in ("original", *cfg["modes"]):
            net, metrics, file = checkpoint(mode, seed, raw)
            alpha = scan_report["selected_alpha"][mode] if mode != "original" else None
            with torch.no_grad():
                pred = np.concatenate([
                    (net(torch.as_tensor(part, dtype=torch.float64)) if mode == "original" else
                     calibrated_forward(net, torch.as_tensor(part, dtype=torch.float64), alpha)).numpy()
                    for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = pred * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([np.linalg.norm(physics.residual(value, parameter)) /
                                   math.sqrt(physics.state_dimension) for value, parameter in zip(state, q)])
            folder = EVALUATION / mode / str(seed)
            folder.mkdir(parents=True)
            vector = folder / "vectors.npz"
            np.savez_compressed(vector, prediction_std=pred, physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"mode": mode, "seed": seed, "alpha": alpha,
                         "standardized_mse": float(np.mean((pred - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "checkpoint_sha256": sha(file), "vectors_sha256": sha(vector)})
    modes = ("original", *cfg["modes"])
    means = {mode: {key: statistics.mean(row[field] for row in rows if row["mode"] == mode)
                    for key, field in (("mse", "standardized_mse"), ("residual", "physical_residual_mean"))}
             for mode in modes}
    wins = {other: {key: sum(
        next(row for row in rows if row["mode"] == "physical" and row["seed"] == seed)[field] <
        next(row for row in rows if row["mode"] == other and row["seed"] == seed)[field]
        for seed in cfg["seeds"]) for key, field in
        (("mse", "standardized_mse"), ("residual", "physical_residual_mean"))}
        for other in modes if other != "physical"}
    result = {"status": "GYPJ_KURAMOTO_PI_V47_EQUAL_GRID_HOLDOUT_EVALUATED",
              "rows": rows, "means": means, "physical_win_counts": wins,
              "selected_alpha": scan_report["selected_alpha"],
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "validation_scan": sha(SCAN), "labels": sha(labels),
                                "label_quality": sha(HOLDOUT / "label_quality.json"),
                                "evaluator": sha(Path(__file__))}}
    (EVALUATION / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--phase", choices=("prepare", "scan", "generate", "evaluate"), required=True)
    args = parser.parse_args()
    result = {"prepare": prepare, "scan": scan, "generate": generate, "evaluate": evaluate}[args.phase]()
    print(json.dumps({key: result[key] for key in ("status", "selected_alpha", "means", "physical_win_counts")
                      if key in result}, indent=2))


if __name__ == "__main__": main()
