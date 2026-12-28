"""Train a larger-budget, validation-selected matched GypJ candidate matrix."""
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
    CONFIG as OLD_CONFIG, LOCK as OLD_LOCK, RUN as OLD_RUN,
    network, residual_module, targets,
)

CONFIG = ROOT / "configs/gypj_baseline_strength_v66.json"
LOCK = ROOT / "configs/gypj_baseline_strength_locked_v66.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_BASELINE_STRENGTH_V66"


def config():
    cfg = json.loads(CONFIG.read_text())
    if (cfg["status"] != "PRESPECIFIED_GYPJ_V66_BASELINE_STRENGTH_BEFORE_NEW_TRAINING" or
            cfg["cells"] != [["ieee118_acpf", "fno1d"], ["kuramoto64", "pinn"],
                             ["nonlinear_heat_fem", "pinn"]] or
            cfg["variants"] != ["original", "physical", "rank_matched_random"] or
            cfg["seeds"] != [0, 1, 2] or
            cfg["test_or_holdout_used_for_selection"] or
            not cfg["holdout_generated_after_checkpoint_freeze"] or
            not cfg["all_arms_and_seeds_required_before_holdout"]):
        raise ValueError("V66 baseline-strength protocol differs")
    return cfg


def sources(cfg):
    files = {"config": CONFIG, "runner": Path(__file__),
             "old_config": OLD_CONFIG, "old_lock": OLD_LOCK,
             "model": ROOT / "rebuttal/gypj_missing_backbones_v58_models.py",
             "old_runner": ROOT / "rebuttal/train_gypj_missing_backbones_v58.py"}
    for system, _ in cfg["cells"]:
        files[f"dataset:{system}"] = system_arrays(system)[5]
    return files


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    old = json.loads(OLD_LOCK.read_text())
    if old["status"] != "LOCKED_GYPJ_MISSING_BACKBONES_V58_UNTRAINED":
        raise ValueError("V66 source training lock differs")
    jobs = []
    for system, kind in cfg["cells"]:
        raw, *_ = system_arrays(system)
        for seed in cfg["seeds"]:
            built = {variant: network(system, kind, variant, seed, raw)
                     for variant in cfg["variants"]}
            original_state = state_sha(built["original"].state_dict())
            if (original_state != state_sha(built["physical"].backbone.state_dict()) or
                    original_state != state_sha(built["rank_matched_random"].backbone.state_dict()) or
                    sum(p.numel() for p in built["physical"].modulator.parameters()) !=
                    sum(p.numel() for p in built["rank_matched_random"].modulator.parameters())):
                raise ValueError(f"V66 paired initialization/capacity differs: {system}/{kind}/{seed}")
            for variant in cfg["variants"][1:]:
                ids, centers, rho, pi, projector = targets(system, variant, seed)
                if (not np.array_equal(centers, raw["q"][ids]) or
                        not np.isin(ids, raw["train"]).all() or
                        rho.shape != (len(ids),) or pi.shape != (len(ids), 2) or
                        abs(float(np.trace(projector)) - round(float(np.trace(projector)))) > 1e-8):
                    raise ValueError(f"V66 train-only geometry target differs: {system}/{variant}/{seed}")
            baseline_file = OLD_RUN / system / kind / "original" / str(seed) / "metrics.json"
            baseline = json.loads(baseline_file.read_text())
            if baseline["status"] != "GYPJ_V58_VALIDATION_SELECTED_CHECKPOINT":
                raise ValueError(f"V66 historical original differs: {system}/{kind}/{seed}")
            jobs.append({"system": system, "kind": kind, "seed": seed,
                         "initial_backbone_sha256": original_state,
                         "old_original_validation_mse": baseline["best_validation_mse"],
                         "old_original_metrics_sha256": sha(baseline_file)})
    report = {"status": "LOCKED_GYPJ_V66_BASELINE_STRENGTH_BEFORE_MODEL_OUTCOMES",
              "config": cfg, "jobs": jobs,
              "source_hashes": {name: sha(path) for name, path in sources(cfg).items()},
              "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def checked():
    cfg = config()
    report = json.loads(LOCK.read_text())
    if (report["status"] != "LOCKED_GYPJ_V66_BASELINE_STRENGTH_BEFORE_MODEL_OUTCOMES" or
            report["config"] != cfg or len(report["jobs"]) != 9 or
            any(report["source_hashes"][name] != sha(path)
                for name, path in sources(cfg).items())):
        raise ValueError("V66 source lock changed")
    return cfg, report


def train(system, kind, variant, seed, device):
    cfg, lock = checked()
    if [system, kind] not in cfg["cells"] or variant not in cfg["variants"] or seed not in cfg["seeds"]:
        raise ValueError("V66 unregistered model")
    folder = RUN / system / kind / variant / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, *_ = system_arrays(system)
    job, = (row for row in lock["jobs"] if row["system"] == system and
            row["kind"] == kind and row["seed"] == seed)
    model = network(system, kind, variant, seed, raw)
    initial_backbone = model if variant == "original" else model.backbone
    if state_sha(initial_backbone.state_dict()) != job["initial_backbone_sha256"]:
        raise ValueError("V66 paired initial weights differ")
    torch.manual_seed(2026116600 + seed)
    torch.set_num_threads(2)
    model = model.to(device).float()
    count = cfg["train_count_by_system"][system]
    original_train = raw["train"].astype(int)
    train_ids = np.random.default_rng(20261166).permutation(original_train)[:count]
    val_ids = raw["val"].astype(int)
    x = torch.as_tensor((raw["q"] - raw["q_mean"]) / raw["q_scale"],
                        dtype=torch.float32, device=device)
    y = torch.as_tensor((raw["z"] - raw["z_mean"]) / raw["z_scale"],
                        dtype=torch.float32, device=device)
    q = torch.as_tensor(raw["q"], dtype=torch.float32, device=device)
    if variant != "original":
        _, centers, rho, pi, _ = targets(system, variant, seed)
        xc = torch.as_tensor((centers - raw["q_mean"]) / raw["q_scale"],
                             dtype=torch.float32, device=device)
        rt = torch.as_tensor(rho, dtype=torch.float32, device=device)
        pt = torch.as_tensor(pi, dtype=torch.float32, device=device)
    residual = residual_module(system, raw) if kind == "pinn" else None
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    def validation():
        model.eval()
        with torch.no_grad():
            return float(np.mean([((model(x[idx]) - y[idx]).square().mean().item())
                                  for idx in np.array_split(val_ids, math.ceil(len(val_ids) / 256))]))

    best, best_epoch = validation(), -1
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    started = time.perf_counter()
    residual_calls = 0
    for epoch in range(cfg["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(train_ids)
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(
            len(xc) if variant != "original" else 1)
        model.train()
        for step, offset in enumerate(range(0, len(order), cfg["batch_size"])):
            ids = order[offset:offset + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x[ids])
            loss = (pred - y[ids]).square().mean()
            if residual is not None:
                n = cfg["pinn_residual_batch_size"]
                physics = residual(pred[:n], q[ids[:n]])
                loss = loss + cfg["pinn_residual_weight"] * physics.square().mean()
                residual_calls += n
            if variant != "original":
                cidx = center_order[(np.arange(cfg["geometry_batch_size"]) +
                                     step * cfg["geometry_batch_size"]) % len(xc)]
                _, aux = model(xc[cidx], return_aux=True)
                loss = (loss + cfg["rho_loss_weight"] *
                        (aux["rho"] - rt[cidx]).square().mean() +
                        cfg["pi_loss_weight"] * .5 *
                        (aux["pi"].clamp_min(1e-6).sqrt() -
                         pt[cidx].clamp_min(1e-6).sqrt()).square().sum(-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"V66 nonfinite loss: {system}/{kind}/{variant}/{seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
        score = validation()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "kind": kind,
                "variant": variant, "seed": seed}, checkpoint)
    report = {"status": "GYPJ_V66_VALIDATION_SELECTED_CHECKPOINT",
              "system": system, "kind": kind, "variant": variant, "seed": seed,
              "best_validation_mse": best, "best_epoch": best_epoch,
              "epochs_completed": cfg["epochs"],
              "pinn_residual_sample_calls": residual_calls,
              "training_wall_sec": time.perf_counter() - started,
              "source_hashes": {"lock": sha(LOCK), "checkpoint": sha(checkpoint)},
              "test_or_holdout_used_for_selection": False}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--system")
    parser.add_argument("--kind")
    parser.add_argument("--variant", default="original")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = (prepare() if args.prepare else
              train(args.system, args.kind, args.variant, args.seed, args.device))
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "kind", "variant", "seed",
                       "best_validation_mse", "training_wall_sec") if key in result}, indent=2))


if __name__ == "__main__":
    main()
