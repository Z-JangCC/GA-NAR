"""Validation-strengthen the original Kuramoto index-FNO before adapter testing."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.train_gypj_missing_backbones_v58 import (
    CONFIG as OLD_CONFIG, RUN as OLD_RUN, backbone,
)

SYSTEM = "kuramoto64"
FAMILY = "fno1d"
CONFIG = ROOT / "configs/gypj_kuramoto_fno_strength_v72.json"
LOCK = ROOT / "configs/gypj_kuramoto_fno_strength_locked_v72.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FNO_STRENGTH_V72"


def config():
    cfg = json.loads(CONFIG.read_text())
    if (cfg["status"] != "PRESPECIFIED_GYPJ_KURAMOTO_FNO_STRENGTH_V72_BEFORE_TRAINING" or
            cfg["system"] != SYSTEM or cfg["family"] != FAMILY or
            cfg["seeds"] != [0, 1, 2] or
            not cfg["holdout_generated_after_all_checkpoints_frozen"] or
            not cfg["old_short_budget_result_retained"] or
            cfg["test_or_holdout_used_for_selection"]):
        raise ValueError("Kuramoto FNO baseline-strength protocol changed")
    return cfg


def sources(cfg):
    files = {
        "config": CONFIG, "trainer": Path(__file__), "old_config": OLD_CONFIG,
        "old_trainer": ROOT / "rebuttal/train_gypj_missing_backbones_v58.py",
        "model": ROOT / "rebuttal/gypj_missing_backbones_v58_models.py",
        "dataset": system_arrays(SYSTEM)[5],
    }
    for seed in cfg["seeds"]:
        old = OLD_RUN / SYSTEM / FAMILY / "original" / str(seed)
        files[f"old_metrics:{seed}"] = old / "metrics.json"
        files[f"old_checkpoint:{seed}"] = old / "checkpoint.pt"
    return files


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    raw, *_ = system_arrays(SYSTEM)
    records = []
    for seed in cfg["seeds"]:
        original = backbone(SYSTEM, FAMILY, seed, raw)
        old = OLD_RUN / SYSTEM / FAMILY / "original" / str(seed) / "metrics.json"
        metrics = json.loads(old.read_text())
        if metrics["status"] != "GYPJ_V58_VALIDATION_SELECTED_CHECKPOINT":
            raise ValueError("Historical Kuramoto FNO checkpoint differs")
        records.append({
            "seed": seed,
            "initial_state_sha256": state_sha(original.state_dict()),
            "old_validation_mse": metrics["best_validation_mse"],
        })
    report = {
        "status": "LOCKED_GYPJ_KURAMOTO_FNO_STRENGTH_V72_BEFORE_TRAINING",
        "config": cfg, "records": records,
        "source_hashes": {name: sha(path) for name, path in sources(cfg).items()},
        "holdout_used_for_selection": False,
    }
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def checked():
    cfg = config()
    lock = json.loads(LOCK.read_text())
    if (lock["status"] != "LOCKED_GYPJ_KURAMOTO_FNO_STRENGTH_V72_BEFORE_TRAINING" or
            lock["config"] != cfg or len(lock["records"]) != 3 or
            any(lock["source_hashes"][name] != sha(path)
                for name, path in sources(cfg).items())):
        raise ValueError("Kuramoto FNO baseline-strength source lock changed")
    return cfg, lock


def train(seed: int, device: str):
    cfg, lock = checked()
    if seed not in cfg["seeds"]:
        raise ValueError("Unregistered Kuramoto FNO seed")
    folder = RUN / "original" / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, *_ = system_arrays(SYSTEM)
    net = backbone(SYSTEM, FAMILY, seed, raw)
    record, = (row for row in lock["records"] if row["seed"] == seed)
    if state_sha(net.state_dict()) != record["initial_state_sha256"]:
        raise ValueError("Kuramoto FNO paired initialization changed")
    net = net.to(device).float()
    torch.set_num_threads(2)
    spec = cfg["original_training"]
    train_ids = np.random.default_rng(20261172).permutation(
        raw["train"].astype(int))[:spec["train_count"]]
    val_ids = raw["val"].astype(int)
    x = torch.as_tensor((raw["q"] - raw["q_mean"]) / raw["q_scale"],
                        dtype=torch.float32, device=device)
    y = torch.as_tensor((raw["z"] - raw["z_mean"]) / raw["z_scale"],
                        dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=spec["learning_rate"],
                                  weight_decay=spec["weight_decay"])

    def validation():
        net.eval()
        with torch.no_grad():
            return float(np.mean([
                (net(x[part]) - y[part]).square().mean().item()
                for part in np.array_split(
                    val_ids, math.ceil(len(val_ids) / 256))]))

    best, best_epoch = validation(), -1
    best_state = {key: value.detach().cpu().clone()
                  for key, value in net.state_dict().items()}
    start = time.perf_counter()
    for epoch in range(spec["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(train_ids)
        net.train()
        for offset in range(0, len(order), spec["batch_size"]):
            ids = order[offset:offset + spec["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = (net(x[ids]) - y[ids]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Kuramoto FNO nonfinite loss: {seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        score = validation()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in net.state_dict().items()}
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "seed": seed}, checkpoint)
    report = {
        "status": "GYPJ_KURAMOTO_FNO_STRENGTH_V72_VALIDATION_SELECTED",
        "seed": seed, "best_validation_mse": best,
        "old_validation_mse": record["old_validation_mse"],
        "best_epoch": best_epoch, "epochs_completed": spec["epochs"],
        "training_wall_sec": time.perf_counter() - start,
        "source_hashes": {"lock": sha(LOCK), "checkpoint": sha(checkpoint)},
        "test_or_holdout_used_for_selection": False,
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def original(seed, raw):
    cfg, _ = checked()
    if seed not in cfg["seeds"]:
        raise ValueError("Unregistered Kuramoto FNO seed")
    folder = RUN / "original" / str(seed)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    if (metrics["status"] != "GYPJ_KURAMOTO_FNO_STRENGTH_V72_VALIDATION_SELECTED" or
            metrics["source_hashes"]["lock"] != sha(LOCK) or
            metrics["source_hashes"]["checkpoint"] != sha(file) or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError("Kuramoto FNO trained original source changed")
    net = backbone(SYSTEM, FAMILY, seed, raw)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"],
                        strict=True)
    return net, file, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train"), required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    report = prepare() if args.phase == "prepare" else train(args.seed, args.device)
    print(json.dumps({key: report[key] for key in
                      ("status", "seed", "best_validation_mse",
                       "old_validation_mse", "best_epoch") if key in report},
                     indent=2))


if __name__ == "__main__":
    main()
