"""Validation-locked frozen-FNO Kuramoto plugin after V58 MSE/residual tradeoff."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ganar.systems import make_system
from rebuttal.gypj_missing_backbones_v58_models import VectorFNO1D
from rebuttal.operator_backbone_ganar_centered_pi import CenteredPiModulator
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.run_gypj_heat_readout_v60 import row_hashes
from rebuttal.train_gypj_missing_backbones_v58 import TARGETS, targets

CONFIG = ROOT / "configs/gypj_kuramoto_fno1d_frozen_plugin_v62.json"
LOCK = ROOT / "configs/gypj_kuramoto_fno1d_frozen_plugin_locked_v62.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FNO1D_FROZEN_V62"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FNO1D_HOLDOUT_V62"
EVAL = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FNO1D_EVAL_V62"
ORIGINAL = ROOT / "rebuttal_runs/E06_GYPJ_MISSING_BACKBONES_V58/kuramoto64/fno1d/original"
SYSTEM = "kuramoto64"


class FrozenFNO1DWithCenteredPi(nn.Module):
    def __init__(self, backbone, projector, mean_pi, scale):
        super().__init__()
        self.backbone = backbone
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        self.modulator = CenteredPiModulator(63, (backbone.width,) * 3,
                                             projector, train_pi_mean=mean_pi,
                                             adapter_scale=scale)

    def forward(self, x, *, return_aux=False):
        return self.backbone(x, self.modulator, return_aux=return_aux)


def config():
    cfg = json.loads(CONFIG.read_text())
    if (cfg["status"] != "PRESPECIFIED_POST_V61_NUMERIC_REPAIR_BEFORE_NEW_HOLDOUT" or
            cfg["variants"] != ["original", "physical", "rank_matched_random"] or
            cfg["seeds"] != [0, 1, 2] or
            not cfg["previous_v58_result_retained"] or
            not cfg["v61_failure_retained"] or
            cfg["pi_sqrt_probability_floor"] != 1e-6 or
            not cfg["holdout_generated_after_all_checkpoints_frozen"] or
            cfg["test_or_holdout_used_for_training_or_selection"]):
        raise ValueError("V62 protocol differs")
    return cfg


def original(seed):
    folder = ORIGINAL / str(seed)
    metrics = json.loads((folder / "metrics.json").read_text())
    file = folder / "checkpoint.pt"
    if (metrics["status"] != "GYPJ_V58_VALIDATION_SELECTED_CHECKPOINT" or
            metrics["source_hashes"]["checkpoint"] != sha(file) or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError(f"V62 original FNO checkpoint differs: {seed}")
    torch.manual_seed(2026115800 + 2 * 10 + seed)
    base = VectorFNO1D(63, 63)
    base.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return base, file, metrics


def model(variant, seed):
    base, _, _ = original(seed)
    if variant == "original":
        return base
    _, _, _, pi, projector = targets(SYSTEM, variant, seed)
    torch.manual_seed(2026116160 + seed)
    return FrozenFNO1DWithCenteredPi(base, projector, float(pi[:, 0].mean()),
                                      config()["adapter_scale"])


def sources():
    return {"config": CONFIG, "runner": Path(__file__),
            "fno_model": ROOT / "rebuttal/gypj_missing_backbones_v58_models.py",
            "centered_modulator": ROOT / "rebuttal/operator_backbone_ganar_centered_pi.py",
            "targets": TARGETS[SYSTEM], "dataset": system_arrays(SYSTEM)[5],
            **{f"original_{seed}": ORIGINAL / str(seed) / "checkpoint.pt"
               for seed in config()["seeds"]}}


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    raw, *_ = system_arrays(SYSTEM)
    records = []
    for seed in cfg["seeds"]:
        orig = model("original", seed)
        physical = model("physical", seed)
        random = model("rank_matched_random", seed)
        if (state_sha(orig.state_dict()) != state_sha(physical.backbone.state_dict()) or
                state_sha(orig.state_dict()) != state_sha(random.backbone.state_dict()) or
                sum(p.numel() for p in physical.modulator.parameters()) !=
                sum(p.numel() for p in random.modulator.parameters()) or
                not all(torch.equal(a, b) for a, b in zip(
                    physical.modulator.parameters(), random.modulator.parameters()))):
            raise ValueError(f"V62 paired FNO plugin mismatch: {seed}")
        for variant in cfg["variants"][1:]:
            ids, centers, rho, pi, projector = targets(SYSTEM, variant, seed)
            if (not np.array_equal(centers, raw["q"][ids]) or
                    not np.isin(ids, raw["train"]).all() or
                    rho.shape != (len(ids),) or pi.shape != (len(ids), 2) or
                    abs(float(np.trace(projector)) - 1) > 1e-8):
                raise ValueError(f"V62 target differs: {variant}/{seed}")
        records.append({"seed": seed, "frozen_backbone_sha256": state_sha(orig.state_dict()),
                        "adapter_trainable_parameters": sum(p.numel() for p in physical.modulator.parameters())})
    report = {"status": "LOCKED_GYPJ_V62_FNO1D_PLUGINS_UNTRAINED",
              "config": cfg, "records": records,
              "source_hashes": {key: sha(path) for key, path in sources().items()},
              "holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def checked():
    cfg = config()
    lock = json.loads(LOCK.read_text())
    if (lock["status"] != "LOCKED_GYPJ_V62_FNO1D_PLUGINS_UNTRAINED" or
            lock["config"] != cfg or len(lock["records"]) != 3 or
            any(lock["source_hashes"][k] != sha(v) for k, v in sources().items())):
        raise ValueError("V62 source lock differs")
    return cfg, lock


def train(variant, seed):
    cfg, lock = checked()
    if variant not in ("physical", "rank_matched_random") or seed not in cfg["seeds"]:
        raise ValueError("V62 unregistered adapter job")
    folder = RUN / variant / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, *_ = system_arrays(SYSTEM)
    net = model(variant, seed)
    record, = (r for r in lock["records"] if r["seed"] == seed)
    if state_sha(net.backbone.state_dict()) != record["frozen_backbone_sha256"]:
        raise ValueError("V62 backbone changed")
    torch.set_num_threads(2)
    x = torch.as_tensor((raw["q"] - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32)
    y = torch.as_tensor((raw["z"] - raw["z_mean"]) / raw["z_scale"], dtype=torch.float32)
    train_ids, val_ids = raw["train"].astype(int), raw["val"].astype(int)
    _, centers, rho, pi, _ = targets(SYSTEM, variant, seed)
    xc = torch.as_tensor((centers - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32)
    rt = torch.as_tensor(rho, dtype=torch.float32)
    pt = torch.as_tensor(pi, dtype=torch.float32)
    params = list(net.modulator.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])

    def validation():
        net.eval()
        with torch.no_grad():
            return float(np.mean([((net(x[ids]) - y[ids]).square().mean().item())
                                  for ids in np.array_split(val_ids, 4)]))

    best, best_epoch = validation(), -1
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    started = time.perf_counter()
    for epoch in range(cfg["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(train_ids)
        geo_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(xc))
        net.train()
        for step, offset in enumerate(range(0, len(order), cfg["batch_size"])):
            ids = order[offset:offset + cfg["batch_size"]]
            cidx = geo_order[(np.arange(cfg["geometry_batch_size"]) +
                              step * cfg["geometry_batch_size"]) % len(xc)]
            optimizer.zero_grad(set_to_none=True)
            prediction = net(x[ids])
            _, aux = net(xc[cidx], return_aux=True)
            loss = ((prediction - y[ids]).square().mean() +
                    cfg["rho_loss_weight"] * (aux["rho"] - rt[cidx]).square().mean() +
                    cfg["pi_loss_weight"] * .5 *
                    (aux["pi"].clamp_min(cfg["pi_sqrt_probability_floor"]).sqrt() -
                     pt[cidx].clamp_min(cfg["pi_sqrt_probability_floor"]).sqrt())
                    .square().sum(-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"V62 nonfinite loss: {variant}/{seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        score = validation()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= cfg["patience"]:
            break
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed}, checkpoint)
    report = {"status": "GYPJ_V62_FROZEN_FNO1D_PLUGIN_VALIDATION_SELECTED",
              "variant": variant, "seed": seed, "best_validation_mse": best,
              "best_epoch": best_epoch, "epochs_completed": epoch + 1,
              "adapter_trainable_parameters": len(params) and sum(p.numel() for p in params),
              "training_wall_sec": time.perf_counter() - started,
              "source_hashes": {"lock": sha(LOCK), "checkpoint": sha(checkpoint)},
              "holdout_used_for_selection": False}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def one(job):
    return train(*job)


def launch(workers):
    cfg, _ = checked()
    jobs = [(variant, seed) for variant in cfg["variants"][1:] for seed in cfg["seeds"]]
    pending = [job for job in jobs if not (RUN / job[0] / str(job[1]) / "metrics.json").exists()]
    print(json.dumps({"jobs": len(jobs), "pending": len(pending)}), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, job): job for job in pending}
        for future in as_completed(futures):
            result = future.result()
            print(json.dumps({k: result[k] for k in
                              ("variant", "seed", "best_validation_mse",
                               "best_epoch", "training_wall_sec")}), flush=True)


def freeze():
    cfg, _ = checked()
    file = RUN / "holdout_lock.json"
    if file.exists():
        raise FileExistsError(file)
    records = []
    for seed in cfg["seeds"]:
        original_net, original_file, _ = original(seed)
        records.append({"variant": "original", "seed": seed,
                        "checkpoint_sha256": sha(original_file),
                        "backbone_sha256": state_sha(original_net.state_dict())})
        for variant in cfg["variants"][1:]:
            folder = RUN / variant / str(seed)
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["status"] != "GYPJ_V62_FROZEN_FNO1D_PLUGIN_VALIDATION_SELECTED" or
                    metrics["source_hashes"]["lock"] != sha(LOCK) or
                    metrics["source_hashes"]["checkpoint"] != sha(checkpoint)):
                raise ValueError("V62 plugin training incomplete")
            records.append({"variant": variant, "seed": seed,
                            "checkpoint_sha256": sha(checkpoint),
                            "best_epoch": metrics["best_epoch"]})
    file.write_text(json.dumps({"status": "LOCKED_GYPJ_V62_ALL_FNO1D_MODELS_HOLDOUT_UNREAD",
                                "records": records, "config_sha256": sha(CONFIG),
                                "training_lock_sha256": sha(LOCK),
                                "holdout_used_for_selection": False}, indent=2) + "\n")
    return file


def generate():
    cfg, _ = checked()
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    freeze_lock = RUN / "holdout_lock.json"
    locked_models = json.loads(freeze_lock.read_text())
    if locked_models["status"] != "LOCKED_GYPJ_V62_ALL_FNO1D_MODELS_HOLDOUT_UNREAD" or len(locked_models["records"]) != 9:
        raise ValueError("V62 models not frozen")
    physical = make_system(SYSTEM)
    z = np.random.default_rng(cfg["holdout_seed"]).uniform(-.3, .3, (cfg["holdout_count"], 63))
    q = np.asarray([physical.parameter_from_state(row) for row in z])
    label_residual = np.asarray([np.linalg.norm(physical.residual(s, parameter)) /
                                 math.sqrt(physical.state_dimension)
                                 for s, parameter in zip(z, q)])
    if q.shape != z.shape or label_residual.max() > 1e-8:
        raise ValueError("V62 physical labels invalid")
    raw, *_ = system_arrays(SYSTEM)
    fresh = row_hashes(q)
    overlap = {key: len(fresh & row_hashes(raw["q"][raw[key].astype(int)]))
               for key in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 63:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if any(overlap.values()) or len(fresh) != len(q):
        raise ValueError("V62 input overlap")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    quality = {"status": "PASS_GYPJ_V62_KURAMOTO_LABELS_UNEVALUATED",
               "count": len(q), "max_label_residual": float(label_residual.max()),
               "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
               "holdout_lock_sha256": sha(freeze_lock)}
    (HOLDOUT / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def evaluate():
    cfg, _ = checked()
    if EVAL.exists():
        raise FileExistsError(EVAL)
    freeze_lock = RUN / "holdout_lock.json"
    frozen = json.loads(freeze_lock.read_text())
    quality = json.loads((HOLDOUT / "quality.json").read_text())
    labels = HOLDOUT / "labels.npz"
    if (quality["status"] != "PASS_GYPJ_V62_KURAMOTO_LABELS_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or
            quality["holdout_lock_sha256"] != sha(freeze_lock) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V62 holdout source differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, *_ = system_arrays(SYSTEM)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system(SYSTEM)
    lookup = {(r["variant"], r["seed"]): r for r in frozen["records"]}
    torch.set_num_threads(4)
    rows = []
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            if variant == "original":
                net, checkpoint, _ = original(seed)
            else:
                checkpoint = RUN / variant / str(seed) / "checkpoint.pt"
                net = model(variant, seed)
                net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            if sha(checkpoint) != lookup[(variant, seed)]["checkpoint_sha256"]:
                raise ValueError("V62 frozen model changed")
            net.double().eval()
            with torch.no_grad():
                pred = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                       for part in np.array_split(x, math.ceil(len(x) / 128))])
            state = pred * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([np.linalg.norm(physics.residual(s, parameter)) /
                                   math.sqrt(physics.state_dimension)
                                   for s, parameter in zip(state, q)])
            vector = EVAL / variant / str(seed) / "vectors.npz"
            vector.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vector, prediction_std=pred, state=state,
                                residual_per_sample=residual)
            rows.append({"variant": variant, "seed": seed,
                         "mse": float(np.mean((pred - y) ** 2)),
                         "residual": float(residual.mean()),
                         "checkpoint_sha256": sha(checkpoint), "vector_sha256": sha(vector)})
    means = {variant: {metric: statistics.mean(row[metric] for row in rows
                                               if row["variant"] == variant)
                       for metric in ("mse", "residual")}
             for variant in cfg["variants"]}
    wins = {other: {metric: sum(next(r[metric] for r in rows if r["variant"] == "physical" and r["seed"] == seed) <
                                next(r[metric] for r in rows if r["variant"] == other and r["seed"] == seed)
                                for seed in cfg["seeds"])
                    for metric in ("mse", "residual")}
            for other in ("original", "rank_matched_random")}
    report = {"status": "GYPJ_V62_KURAMOTO_FNO1D_ALL_ARMS_EVALUATED",
              "rows": rows, "means": means, "physical_wins": wins,
              "source_hashes": {"holdout_lock": sha(freeze_lock), "labels": sha(labels),
                                "code": sha(Path(__file__))},
              "submitted_final_method_certified": False}
    (EVAL / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train", "freeze", "generate", "evaluate"), required=True)
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.phase == "prepare": result = prepare()
    elif args.phase == "train": result = train(args.variant, args.seed)
    elif args.phase == "freeze": result = {"status": "FROZEN", "path": str(freeze())}
    elif args.phase == "generate": result = generate()
    else: result = evaluate()
    print(json.dumps({k: result[k] for k in
                      ("status", "variant", "seed", "best_validation_mse", "count",
                       "means", "physical_wins") if k in result}, indent=2))


if __name__ == "__main__": main()
