"""Prospective paired frozen-FNO adapter test for the IEEE GypJ cell."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.confirm_gypj_three_system_v56 import state_from_prediction
from rebuttal.evaluate_gypj_baseline_strength_v66 import checkpoint as v66_checkpoint
from rebuttal.evaluate_gypj_baseline_strength_v66 import row_hashes
from rebuttal.gypj_missing_backbones_v58_models import real_parameter_count
from rebuttal.operator_backbone_ganar_centered_pi import CenteredPiModulator
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.train_gypj_missing_backbones_v58 import TARGETS, targets

SYSTEM = "ieee118_acpf"
FAMILY = "fno1d"
CONFIG = ROOT / "configs/gypj_ieee_fno_frozen_v70.json"
LOCK = ROOT / "configs/gypj_ieee_fno_frozen_locked_v70.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FNO_FROZEN_V70"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FNO_HOLDOUT_V70"
EVAL = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FNO_EVAL_V70"
VARIANTS = ("original", "physical", "rank_matched_random")


class FrozenFNO1DWithCenteredPi(nn.Module):
    def __init__(self, backbone, projector, train_pi_mean, scale):
        super().__init__()
        self.backbone = backbone
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        self.modulator = CenteredPiModulator(
            backbone.input_dim, (backbone.width,) * 3, projector,
            train_pi_mean=train_pi_mean, adapter_scale=scale)

    def forward(self, x, *, return_aux=False):
        return self.backbone(x, self.modulator, return_aux=return_aux)


def config():
    cfg = json.loads(CONFIG.read_text())
    if (cfg["status"] != "PRESPECIFIED_GYPJ_IEEE_FNO_FROZEN_V70_BEFORE_TRAINING" or
            cfg["system"] != SYSTEM or cfg["family"] != FAMILY or
            cfg["variants"] != list(VARIANTS) or cfg["seeds"] != [0, 1, 2] or
            not cfg["all_arms_and_seeds_required_before_holdout"] or
            not cfg["holdout_generated_after_checkpoint_freeze"] or
            not cfg["previous_adverse_result_retained"] or
            cfg["test_or_holdout_used_for_training_or_selection"]):
        raise ValueError("IEEE FNO prospective protocol changed")
    return cfg


def original(seed, raw):
    net, path, metrics = v66_checkpoint(SYSTEM, FAMILY, "original", seed, raw)
    return net, path, metrics


def model(variant, seed, raw):
    base, _, _ = original(seed, raw)
    if variant == "original":
        return base
    _, _, _, pi, projector = targets(SYSTEM, variant, seed)
    torch.manual_seed(2026117000 + seed)
    net = FrozenFNO1DWithCenteredPi(
        base, projector, float(pi[:, 0].mean()), config()["adapter_scale"])
    if net.modulator.adapter_scale != config()["adapter_scale"]:
        raise ValueError("IEEE FNO common adapter scale changed")
    return net


def sources(cfg):
    files = {
        "config": CONFIG,
        "runner": Path(__file__),
        "dataset": system_arrays(SYSTEM)[5],
        "model": ROOT / "rebuttal/gypj_missing_backbones_v58_models.py",
        "modulator": ROOT / "rebuttal/operator_backbone_ganar_centered_pi.py",
        "v58_trainer": ROOT / "rebuttal/train_gypj_missing_backbones_v58.py",
        "v66_trainer": ROOT / "rebuttal/train_gypj_baseline_strength_v66.py",
        "v66_train_lock": ROOT / "configs/gypj_baseline_strength_locked_v66.json",
    }
    for slot in ("physical", "0", "1", "2"):
        files[f"targets:{slot}"] = TARGETS[SYSTEM] / slot / "targets.npz"
    for seed in cfg["seeds"]:
        folder = ROOT / f"rebuttal_runs/E06_GYPJ_BASELINE_STRENGTH_V66/{SYSTEM}/{FAMILY}/original/{seed}"
        files[f"original_checkpoint:{seed}"] = folder / "checkpoint.pt"
        files[f"original_metrics:{seed}"] = folder / "metrics.json"
    return files


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    raw, *_ = system_arrays(SYSTEM)
    records = []
    for seed in cfg["seeds"]:
        built = {variant: model(variant, seed, raw) for variant in VARIANTS}
        a, b = built["physical"], built["rank_matched_random"]
        if (state_sha(built["original"].state_dict()) != state_sha(a.backbone.state_dict()) or
                state_sha(a.backbone.state_dict()) != state_sha(b.backbone.state_dict()) or
                real_parameter_count(a.modulator) != real_parameter_count(b.modulator) or
                not all(torch.equal(pa, pb) for pa, pb in
                        zip(a.modulator.parameters(), b.modulator.parameters()))):
            raise ValueError(f"Frozen FNO pairing/capacity mismatch: {seed}")
        for variant in VARIANTS[1:]:
            ids, centers, rho, pi, projector = targets(SYSTEM, variant, seed)
            if (not np.array_equal(centers, raw["q"][ids]) or
                    not np.isin(ids, raw["train"]).all() or
                    np.intersect1d(ids, raw["val"]).size or
                    np.intersect1d(ids, raw["test"]).size or
                    rho.shape != (len(ids),) or pi.shape != (len(ids), 2) or
                    abs(float(np.trace(projector)) - round(float(np.trace(projector)))) > 1e-8):
                raise ValueError(f"Frozen FNO target source mismatch: {variant}/{seed}")
        _, path, metrics = original(seed, raw)
        records.append({
            "seed": seed, "original_checkpoint_sha256": sha(path),
            "original_validation_mse": metrics["best_validation_mse"],
            "frozen_backbone_state_sha256": state_sha(built["original"].state_dict()),
            "original_parameters": real_parameter_count(built["original"]),
            "adapted_parameters": real_parameter_count(a),
            "adapter_trainable_parameters": real_parameter_count(a.modulator),
        })
    report = {
        "status": "LOCKED_GYPJ_IEEE_FNO_FROZEN_V70_BEFORE_TRAINING",
        "config": cfg, "records": records,
        "source_hashes": {name: sha(path) for name, path in sources(cfg).items()},
        "holdout_used_for_selection": False,
    }
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def checked():
    cfg = config()
    lock = json.loads(LOCK.read_text())
    if (lock["status"] != "LOCKED_GYPJ_IEEE_FNO_FROZEN_V70_BEFORE_TRAINING" or
            lock["config"] != cfg or len(lock["records"]) != 3 or
            any(lock["source_hashes"][name] != sha(path)
                for name, path in sources(cfg).items())):
        raise ValueError("IEEE FNO source lock changed")
    return cfg, lock


def train(variant, seed, device):
    cfg, lock = checked()
    if variant not in VARIANTS[1:] or seed not in cfg["seeds"]:
        raise ValueError("Unregistered frozen FNO adapter")
    folder = RUN / variant / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, *_ = system_arrays(SYSTEM)
    net = model(variant, seed, raw).to(device).float()
    record, = (row for row in lock["records"] if row["seed"] == seed)
    if state_sha(net.backbone.state_dict()) != record["frozen_backbone_state_sha256"]:
        raise ValueError("Frozen FNO original backbone changed")
    torch.set_num_threads(2)
    x = torch.as_tensor((raw["q"] - raw["q_mean"]) / raw["q_scale"],
                        dtype=torch.float32, device=device)
    y = torch.as_tensor((raw["z"] - raw["z_mean"]) / raw["z_scale"],
                        dtype=torch.float32, device=device)
    train_ids = np.random.default_rng(20261166).permutation(
        raw["train"].astype(int))[:cfg["train_count"]]
    val_ids = raw["val"].astype(int)
    ids, centers, rho, pi, _ = targets(SYSTEM, variant, seed)
    xc = torch.as_tensor((centers - raw["q_mean"]) / raw["q_scale"],
                         dtype=torch.float32, device=device)
    rt = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pt = torch.as_tensor(pi, dtype=torch.float32, device=device)
    params = list(net.modulator.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])

    def validation():
        net.eval()
        with torch.no_grad():
            return float(np.mean([((net(x[part]) - y[part]).square().mean().item())
                                  for part in np.array_split(
                                      val_ids, math.ceil(len(val_ids) / 256))]))

    best, best_epoch = validation(), -1
    if abs(best - record["original_validation_mse"]) > 2e-8:
        raise ValueError("Epoch-zero adapter is not the exact original function")
    best_state = {key: value.detach().cpu().clone()
                  for key, value in net.state_dict().items()}
    started = time.perf_counter()
    epoch = -1
    for epoch in range(cfg["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(train_ids)
        center_order = np.random.default_rng(
            seed * 1000003 + epoch + 700001).permutation(len(xc))
        net.train()
        for step, offset in enumerate(range(0, len(order), cfg["batch_size"])):
            batch = order[offset:offset + cfg["batch_size"]]
            cidx = center_order[(np.arange(cfg["geometry_batch_size"]) +
                                 step * cfg["geometry_batch_size"]) % len(xc)]
            optimizer.zero_grad(set_to_none=True)
            pred = net(x[batch])
            _, aux = net(xc[cidx], return_aux=True)
            loss = ((pred - y[batch]).square().mean() +
                    cfg["rho_loss_weight"] * (aux["rho"] - rt[cidx]).square().mean() +
                    cfg["pi_loss_weight"] * .5 *
                    (aux["pi"].clamp_min(cfg["pi_sqrt_probability_floor"]).sqrt() -
                     pt[cidx].clamp_min(cfg["pi_sqrt_probability_floor"]).sqrt())
                    .square().sum(-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Frozen FNO nonfinite loss: {variant}/{seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        score = validation()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in net.state_dict().items()}
        if epoch - best_epoch >= cfg["patience"]:
            break
    if state_sha(net.backbone.state_dict()) != record["frozen_backbone_state_sha256"]:
        raise ValueError("Frozen FNO backbone changed during adapter training")
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed}, checkpoint)
    report = {
        "status": "GYPJ_IEEE_FNO_FROZEN_V70_VALIDATION_SELECTED",
        "variant": variant, "seed": seed,
        "best_validation_mse": best, "best_epoch": best_epoch,
        "epochs_completed": epoch + 1,
        "adapter_trainable_parameters": real_parameter_count(net.modulator),
        "training_wall_sec": time.perf_counter() - started,
        "source_hashes": {"lock": sha(LOCK), "checkpoint": sha(checkpoint)},
        "test_or_holdout_used_for_selection": False,
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def checkpoint(variant, seed, raw):
    if variant == "original":
        return original(seed, raw)
    folder = RUN / variant / str(seed)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    if (metrics["status"] != "GYPJ_IEEE_FNO_FROZEN_V70_VALIDATION_SELECTED" or
            metrics["source_hashes"]["lock"] != sha(LOCK) or
            metrics["source_hashes"]["checkpoint"] != sha(file) or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError(f"Frozen FNO checkpoint changed: {variant}/{seed}")
    net = model(variant, seed, raw)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"],
                        strict=True)
    return net, file, metrics


def freeze():
    cfg, _ = checked()
    file = RUN / "holdout_lock.json"
    if file.exists():
        raise FileExistsError(file)
    raw, *_ = system_arrays(SYSTEM)
    records = []
    for seed in cfg["seeds"]:
        for variant in VARIANTS:
            net, checkpoint_file, metrics = checkpoint(variant, seed, raw)
            records.append({
                "variant": variant, "seed": seed,
                "checkpoint_sha256": sha(checkpoint_file),
                "best_validation_mse": metrics["best_validation_mse"],
                "best_epoch": metrics["best_epoch"],
                "total_real_parameters": real_parameter_count(net),
            })
    for seed in cfg["seeds"]:
        a, b = (next(row for row in records if row["seed"] == seed and
                     row["variant"] == variant) for variant in VARIANTS[1:])
        if a["total_real_parameters"] != b["total_real_parameters"]:
            raise ValueError("Frozen FNO capacity mismatch")
    report = {
        "status": "LOCKED_GYPJ_IEEE_FNO_V70_ALL_MODELS_HOLDOUT_UNREAD",
        "records": records, "config_sha256": sha(CONFIG),
        "train_lock_sha256": sha(LOCK), "holdout_used_for_selection": False,
    }
    file.write_text(json.dumps(report, indent=2) + "\n")
    return report


def generate():
    cfg, _ = checked()
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    model_lock = RUN / "holdout_lock.json"
    frozen = json.loads(model_lock.read_text())
    if (frozen["status"] != "LOCKED_GYPJ_IEEE_FNO_V70_ALL_MODELS_HOLDOUT_UNREAD" or
            len(frozen["records"]) != 9 or
            frozen["config_sha256"] != sha(CONFIG) or
            frozen["train_lock_sha256"] != sha(LOCK)):
        raise ValueError("Frozen FNO models not locked")
    physical = make_system(SYSTEM)
    rng = np.random.default_rng(cfg["holdout_seed"])
    scale = rng.uniform(.85, 1.15, (cfg["holdout_count"], 1))
    q = scale * (1 + rng.uniform(-.05, .05, (cfg["holdout_count"], 99)))
    with ProcessPoolExecutor(max_workers=8) as pool:
        z = np.concatenate(list(pool.map(
            _generate_chunk, [(SYSTEM, part) for part in np.array_split(q, 8)])))
    label_residual = np.asarray([
        np.linalg.norm(physical.residual(state, parameter)) /
        math.sqrt(physical.state_dimension) for state, parameter in zip(z, q)])
    if (z.shape != (cfg["holdout_count"], physical.state_dimension) or
            label_residual.max() > 1e-8):
        raise ValueError("Frozen FNO physical label quality failed")
    raw, *_ = system_arrays(SYSTEM)
    fresh = row_hashes(q)
    overlap = {name: len(fresh & row_hashes(raw["q"][raw[name].astype(int)]))
               for name in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 99:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("Frozen FNO physical holdout overlaps prior samples")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {
        "status": "PASS_GYPJ_IEEE_FNO_V70_LABELS_UNEVALUATED",
        "count": len(q), "max_label_residual": float(label_residual.max()),
        "exact_input_overlaps": overlap,
        "source_hashes": {"labels": sha(labels), "model_lock": sha(model_lock)},
    }
    (HOLDOUT / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate():
    cfg, _ = checked()
    if EVAL.exists():
        raise FileExistsError(EVAL)
    model_lock = RUN / "holdout_lock.json"
    frozen = json.loads(model_lock.read_text())
    labels = HOLDOUT / "labels.npz"
    quality = json.loads((HOLDOUT / "quality.json").read_text())
    if (quality["status"] != "PASS_GYPJ_IEEE_FNO_V70_LABELS_UNEVALUATED" or
            quality["source_hashes"]["labels"] != sha(labels) or
            quality["source_hashes"]["model_lock"] != sha(model_lock) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("Frozen FNO holdout source changed")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, *_ = system_arrays(SYSTEM)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z[:, raw["retained_output_indices"].astype(int)] -
         raw["z_mean"]) / raw["z_scale"]
    physical = make_system(SYSTEM)
    records = {(row["variant"], row["seed"]): row for row in frozen["records"]}
    torch.set_num_threads(4)
    rows = []
    for seed in cfg["seeds"]:
        for variant in VARIANTS:
            net, file, _ = checkpoint(variant, seed, raw)
            if sha(file) != records[(variant, seed)]["checkpoint_sha256"]:
                raise ValueError("Frozen FNO checkpoint hash changed")
            net.double().eval()
            with torch.no_grad():
                pred = np.concatenate([
                    net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                    for part in np.array_split(x, math.ceil(len(x) / 128))])
            state = state_from_prediction(SYSTEM, pred, z, raw)
            residual = np.asarray([
                np.linalg.norm(physical.residual(s, parameter)) /
                math.sqrt(physical.state_dimension)
                for s, parameter in zip(state, q)])
            vector = EVAL / variant / str(seed) / "vectors.npz"
            vector.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vector, prediction_std=pred, state=state,
                                residual_per_sample=residual)
            rows.append({
                "variant": variant, "seed": seed,
                "mse": float(np.mean((pred - y) ** 2)),
                "residual": float(residual.mean()),
                "checkpoint_sha256": sha(file), "vector_sha256": sha(vector),
            })
    means = {variant: {metric: statistics.mean(
        row[metric] for row in rows if row["variant"] == variant)
        for metric in ("mse", "residual")} for variant in VARIANTS}
    wins = {other: {metric: sum(
        next(row[metric] for row in rows if row["variant"] == "physical" and
             row["seed"] == seed) <
        next(row[metric] for row in rows if row["variant"] == other and
             row["seed"] == seed)
        for seed in cfg["seeds"]) for metric in ("mse", "residual")}
        for other in ("original", "rank_matched_random")}
    result = {
        "status": "GYPJ_IEEE_FNO_V70_ALL_ARMS_EVALUATED",
        "system": SYSTEM, "family": FAMILY, "rows": rows,
        "means": means, "physical_wins": wins,
        "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
        "source_hashes": {
            "model_lock": sha(model_lock), "labels": sha(labels),
            "evaluator": sha(Path(__file__)),
        },
    }
    (EVAL / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train", "freeze",
                                            "generate", "evaluate"), required=True)
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = {"prepare": prepare, "train": lambda: train(
        args.variant, args.seed, args.device), "freeze": freeze,
        "generate": generate, "evaluate": evaluate}[args.phase]()
    print(json.dumps({key: result[key] for key in
                      ("status", "variant", "seed", "best_validation_mse",
                       "best_epoch", "count", "means", "physical_wins")
                      if key in result}, indent=2))


if __name__ == "__main__":
    main()
