"""Fresh physical holdouts after the stronger GypJ model checkpoints freeze."""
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
from rebuttal.confirm_gypj_three_system_v56 import state_from_prediction
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.train_gypj_baseline_strength_v66 import (
    CONFIG, LOCK as TRAIN_LOCK, RUN as TRAINING, checked, network,
)

LOCK_ROOT = ROOT / "configs/gypj_baseline_strength_eval_locked_v66"
HOLDOUT_ROOT = ROOT / "rebuttal_runs/E06_GYPJ_BASELINE_STRENGTH_HOLDOUT_V66"
EVAL_ROOT = ROOT / "rebuttal_runs/E06_GYPJ_BASELINE_STRENGTH_EVAL_V66"


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def checkpoint(system, kind, variant, seed, raw):
    folder = TRAINING / system / kind / variant / str(seed)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    if (metrics["status"] != "GYPJ_V66_VALIDATION_SELECTED_CHECKPOINT" or
            metrics["source_hashes"]["lock"] != sha(TRAIN_LOCK) or
            metrics["source_hashes"]["checkpoint"] != sha(file) or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError(f"V66 checkpoint differs: {system}/{kind}/{variant}/{seed}")
    net = network(system, kind, variant, seed, raw)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net, file, metrics


def freeze(system):
    cfg, train_lock = checked()
    family, = (kind for name, kind in cfg["cells"] if name == system)
    folder = LOCK_ROOT / system
    if folder.exists():
        raise FileExistsError(folder)
    raw, *_ = system_arrays(system)
    records = []
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            net, file, metrics = checkpoint(system, family, variant, seed, raw)
            records.append({"seed": seed, "variant": variant,
                            "checkpoint_sha256": sha(file),
                            "best_validation_mse": metrics["best_validation_mse"],
                            "best_epoch": metrics["best_epoch"],
                            "total_real_parameters": sum(p.numel() * (2 if p.is_complex() else 1)
                                                         for p in net.parameters())})
    if len(records) != 9:
        raise ValueError("V66 incomplete model triplets")
    old = [row["old_original_validation_mse"] for row in train_lock["jobs"]
           if row["system"] == system]
    new = [row["best_validation_mse"] for row in records if row["variant"] == "original"]
    if statistics.mean(new) >= statistics.mean(old):
        raise ValueError(f"V66 stronger original not validation-selected: {system}")
    for seed in cfg["seeds"]:
        trio = [row for row in records if row["seed"] == seed]
        if trio[1]["total_real_parameters"] != trio[2]["total_real_parameters"]:
            raise ValueError("V66 adapted capacity mismatch")
    folder.mkdir(parents=True)
    file = folder / "manifest.json"
    report = {"status": "LOCKED_GYPJ_V66_NINE_CHECKPOINTS_HOLDOUT_UNREAD",
              "system": system, "family": family, "records": records,
              "old_original_mean_validation_mse": statistics.mean(old),
              "new_original_mean_validation_mse": statistics.mean(new),
              "source_hashes": {"config": sha(CONFIG), "train_lock": sha(TRAIN_LOCK),
                                "dataset": sha(system_arrays(system)[5]),
                                "evaluator": sha(Path(__file__))},
              "test_or_holdout_used_for_selection": False}
    file.write_text(json.dumps(report, indent=2) + "\n")
    return report


def locked(system):
    cfg, _ = checked()
    file = LOCK_ROOT / system / "manifest.json"
    report = json.loads(file.read_text())
    if (report["status"] != "LOCKED_GYPJ_V66_NINE_CHECKPOINTS_HOLDOUT_UNREAD" or
            report["system"] != system or len(report["records"]) != 9 or
            report["source_hashes"]["config"] != sha(CONFIG) or
            report["source_hashes"]["train_lock"] != sha(TRAIN_LOCK) or
            report["source_hashes"]["dataset"] != sha(system_arrays(system)[5]) or
            report["source_hashes"]["evaluator"] != sha(Path(__file__))):
        raise ValueError("V66 holdout source lock differs")
    return cfg, report


def generate(system):
    cfg, lock = locked(system)
    folder = HOLDOUT_ROOT / system
    if folder.exists():
        raise FileExistsError(folder)
    n = cfg["holdout_count"]
    rng = np.random.default_rng(cfg["holdout_seed_by_system"][system])
    physical = make_system(system)
    if system == "ieee118_acpf":
        scale = rng.uniform(.85, 1.15, (n, 1))
        q = scale * (1 + rng.uniform(-.05, .05, (n, 99)))
    elif system == "nonlinear_heat_fem":
        q = rng.uniform(-1, 1, (n, 16))
    else:
        z = rng.uniform(-.3, .3, (n, 63))
        q = np.asarray([physical.parameter_from_state(row) for row in z])
    if system != "kuramoto64":
        with ProcessPoolExecutor(max_workers=8) as pool:
            z = np.concatenate(list(pool.map(_generate_chunk,
                          [(system, part) for part in np.array_split(q, 8)])))
    label_residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                                 math.sqrt(physical.state_dimension)
                                 for state, parameter in zip(z, q)])
    if (z.shape != (n, physical.state_dimension) or not np.isfinite(z).all() or
            label_residual.max() > 1e-8):
        raise ValueError(f"V66 physical label quality failed: {system}")
    raw, *_ = system_arrays(system)
    fresh = row_hashes(q)
    overlap = {name: len(fresh & row_hashes(raw["q"][raw[name].astype(int)]))
               for name in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == q.shape[1]:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError(f"V66 holdout input overlaps prior data: {system}")
    folder.mkdir(parents=True)
    labels = folder / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "PASS_GYPJ_V66_PHYSICAL_LABELS_UNEVALUATED",
              "system": system, "count": len(q),
              "max_label_residual": float(label_residual.max()),
              "exact_input_overlaps": overlap,
              "source_hashes": {"labels": sha(labels),
                                "model_lock": sha(LOCK_ROOT / system / "manifest.json")},
              "evaluation_started": False}
    (folder / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate(system):
    cfg, lock = locked(system)
    family = lock["family"]
    folder = EVAL_ROOT / system
    if folder.exists():
        raise FileExistsError(folder)
    labels = HOLDOUT_ROOT / system / "labels.npz"
    quality = json.loads((labels.parent / "quality.json").read_text())
    if (quality["status"] != "PASS_GYPJ_V66_PHYSICAL_LABELS_UNEVALUATED" or
            quality["source_hashes"]["labels"] != sha(labels) or
            quality["source_hashes"]["model_lock"] !=
            sha(LOCK_ROOT / system / "manifest.json") or
            quality["evaluation_started"] or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V66 physical holdout source differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, *_ = system_arrays(system)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = ((z[:, raw["retained_output_indices"].astype(int)]
          if system == "ieee118_acpf" else z) - raw["z_mean"]) / raw["z_scale"]
    physics = make_system(system)
    frozen = {(row["variant"], row["seed"]): row for row in lock["records"]}
    torch.set_num_threads(4)
    rows = []
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            net, file, _ = checkpoint(system, family, variant, seed, raw)
            if sha(file) != frozen[(variant, seed)]["checkpoint_sha256"]:
                raise ValueError(f"V66 frozen checkpoint differs: {system}/{variant}/{seed}")
            net.double().eval()
            with torch.no_grad():
                pred = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                       for part in np.array_split(x, math.ceil(len(x) / 128))])
            state = state_from_prediction(system, pred, z, raw)
            residual = np.asarray([np.linalg.norm(physics.residual(s, parameter)) /
                                   math.sqrt(physics.state_dimension)
                                   for s, parameter in zip(state, q)])
            vector = folder / variant / str(seed) / "vectors.npz"
            vector.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vector, prediction_std=pred,
                                state=state, residual_per_sample=residual)
            rows.append({"system": system, "family": family,
                         "variant": variant, "seed": seed,
                         "mse": float(np.mean((pred - y) ** 2)),
                         "residual": float(residual.mean()),
                         "checkpoint_sha256": sha(file),
                         "vector_sha256": sha(vector)})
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
    result = {"status": "GYPJ_V66_STRONGER_BASELINE_ALL_ARMS_EVALUATED",
              "system": system, "family": family, "rows": rows,
              "means": means, "physical_wins": wins,
              "holdout_count": len(q),
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"model_lock": sha(LOCK_ROOT / system / "manifest.json"),
                                "labels": sha(labels), "evaluator": sha(Path(__file__))}}
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("freeze", "generate", "evaluate"), required=True)
    parser.add_argument("--system", required=True)
    args = parser.parse_args()
    result = {"freeze": freeze, "generate": generate,
              "evaluate": evaluate}[args.phase](args.system)
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "family", "count", "means", "physical_wins")
                      if key in result}, indent=2))


if __name__ == "__main__":
    main()
