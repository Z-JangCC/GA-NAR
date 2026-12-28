"""Repair the zero-readout Heat DeepONet path with matched trained arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.train_gypj_missing_backbones_v58 import TARGETS, targets
from rebuttal.train_gypj_v59 import heat_original, model as old_model

CONFIG = ROOT / "configs/gypj_heat_deeponet_readout_v64.json"
LOCK = ROOT / "configs/gypj_heat_deeponet_readout_locked_v64.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_DEEPONET_READOUT_V64"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_DEEPONET_READOUT_HOLDOUT_V64"
EVAL = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_DEEPONET_READOUT_EVAL_V64"
SYSTEM = "nonlinear_heat_fem"


def config():
    cfg = json.loads(CONFIG.read_text())
    if (cfg["status"] != "PRESPECIFIED_GYPJ_V64_VALIDATION_LR_FIX_BEFORE_NEW_HOLDOUT" or
            cfg["seeds"] != [0, 1, 2] or
            cfg["variants"] != ["original", "physical", "rank_matched_random"] or
            cfg["learning_rate"] != 1e-5 or
            not cfg["v58_v59_v60_identity_results_retained"] or
            not cfg["holdout_generated_after_all_checkpoints_frozen"] or
            cfg["test_or_holdout_used_for_training_or_selection"]):
        raise ValueError("V64 protocol differs")
    return cfg


def network(variant, seed):
    cfg = config()
    net = old_model(SYSTEM, variant, seed)
    if variant != "original":
        net.modulator.adapter_scale = cfg["adapter_scale"]
    for p in net.parameters():
        p.requires_grad_(False)
    base = net if variant == "original" else net.backbone
    for layer in (base.branch[-1], base.input_skip):
        for p in layer.parameters():
            p.requires_grad_(True)
    if variant != "original":
        for p in net.modulator.parameters():
            p.requires_grad_(True)
    return net


def assets():
    return {"config": CONFIG, "runner": Path(__file__),
            "validation_diagnostic": ROOT / config()["diagnostic"],
            "v59_model_loader": ROOT / "rebuttal/train_gypj_v59.py",
            "wrapper": ROOT / "rebuttal/operator_backbone_ganar_kuramoto.py",
            "data": system_arrays(SYSTEM)[5], "targets": TARGETS[SYSTEM],
            **{f"original_{seed}": heat_original(seed)[1] for seed in config()["seeds"]}}


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    diagnostic = json.loads((ROOT / cfg["diagnostic"]).read_text())
    selected = [row for row in diagnostic["rows"]
                if row["learning_rate"] == cfg["learning_rate"]]
    if (diagnostic["status"] != "GYPJ_V63_HEAT_READOUT_TRAIN_VALIDATION_DIAGNOSTIC" or
            len(selected) != 3 or not all(row["validation_improved"] for row in selected)):
        raise ValueError("V64 validation-only learning-rate evidence differs")
    raw, *_ = system_arrays(SYSTEM)
    records = []
    for seed in cfg["seeds"]:
        models = {variant: network(variant, seed) for variant in cfg["variants"]}
        original = models["original"]
        if original.branch[-1].weight.abs().max() != 0 or original.branch[-1].bias.abs().max() != 0:
            raise ValueError("V64 zero-readout diagnosis differs")
        initial = state_sha(original.state_dict())
        for variant in cfg["variants"][1:]:
            net = models[variant]
            if state_sha(net.backbone.state_dict()) != initial:
                raise ValueError("V64 initial backbone mismatch")
            ids, centers, rho, pi, projector = targets(SYSTEM, variant, seed)
            if (not np.array_equal(centers, raw["q"][ids]) or
                    not np.isin(ids, raw["train"]).all() or
                    abs(float(np.trace(projector)) - 3) > 1e-8):
                raise ValueError("V64 train-only target mismatch")
        p = sum(p.numel() for p in models["physical"].parameters() if p.requires_grad)
        r = sum(p.numel() for p in models["rank_matched_random"].parameters() if p.requires_grad)
        if p != r:
            raise ValueError("V64 matched capacity differs")
        records.append({"seed": seed, "initial_backbone_sha256": initial,
                        "original_trainable": sum(p.numel() for p in original.parameters() if p.requires_grad),
                        "physical_trainable": p, "random_trainable": r})
    report = {"status": "LOCKED_GYPJ_V64_READOUT_REPAIR_BEFORE_TRAINING",
              "config": cfg, "records": records,
              "source_hashes": {k: sha(v) for k, v in assets().items()},
              "holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def checked():
    cfg = config()
    lock = json.loads(LOCK.read_text())
    if (lock["status"] != "LOCKED_GYPJ_V64_READOUT_REPAIR_BEFORE_TRAINING" or
            lock["config"] != cfg or len(lock["records"]) != 3 or
            any(lock["source_hashes"][k] != sha(v) for k, v in assets().items())):
        raise ValueError("V64 source lock differs")
    return cfg, lock


def train(variant, seed):
    cfg, lock = checked()
    if variant not in cfg["variants"] or seed not in cfg["seeds"]:
        raise ValueError("V64 unregistered job")
    folder = RUN / variant / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, *_ = system_arrays(SYSTEM)
    record, = (r for r in lock["records"] if r["seed"] == seed)
    net = network(variant, seed)
    base = net if variant == "original" else net.backbone
    if state_sha(base.state_dict()) != record["initial_backbone_sha256"]:
        raise ValueError("V64 initial checkpoint differs")
    torch.set_num_threads(2)
    x = torch.as_tensor((raw["q"] - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32)
    y = torch.as_tensor((raw["z"] - raw["z_mean"]) / raw["z_scale"], dtype=torch.float32)
    train_ids, val_ids = raw["train"].astype(int), raw["val"].astype(int)
    if variant != "original":
        _, centers, rho, pi, _ = targets(SYSTEM, variant, seed)
        xc = torch.as_tensor((centers - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32)
        rt = torch.as_tensor(rho, dtype=torch.float32)
        pt = torch.as_tensor(pi, dtype=torch.float32)
    params = [p for p in net.parameters() if p.requires_grad]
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
        geo_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(
            len(xc) if variant != "original" else 1)
        net.train()
        for step, offset in enumerate(range(0, len(order), cfg["batch_size"])):
            ids = order[offset:offset + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = (net(x[ids]) - y[ids]).square().mean()
            if variant != "original":
                cidx = geo_order[(np.arange(cfg["geometry_batch_size"]) +
                                  step * cfg["geometry_batch_size"]) % len(xc)]
                _, aux = net(xc[cidx], return_aux=True)
                loss = (loss + cfg["rho_loss_weight"] * (aux["rho"] - rt[cidx]).square().mean()
                        + cfg["pi_loss_weight"] * .5 *
                        (aux["pi"].clamp_min(0).sqrt() - pt[cidx].clamp_min(0).sqrt())
                        .square().sum(-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"V64 nonfinite loss: {variant}/{seed}")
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
    file = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed}, file)
    report = {"status": "GYPJ_V64_READOUT_TRAINED_VALIDATION_SELECTED",
              "variant": variant, "seed": seed, "best_validation_mse": best,
              "best_epoch": best_epoch, "epochs_completed": epoch + 1,
              "trainable_parameters": sum(p.numel() for p in params),
              "training_wall_sec": time.perf_counter() - started,
              "source_hashes": {"lock": sha(LOCK), "checkpoint": sha(file)},
              "holdout_used_for_selection": False}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def one(job):
    return train(*job)


def launch(workers):
    cfg, _ = checked()
    jobs = [(variant, seed) for variant in cfg["variants"] for seed in cfg["seeds"]]
    pending = [job for job in jobs if not (RUN / job[0] / str(job[1]) / "metrics.json").exists()]
    print(json.dumps({"jobs": len(jobs), "pending": len(pending)}), flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, job): job for job in pending}
        for future in as_completed(futures):
            try:
                report = future.result()
                print(json.dumps({k: report[k] for k in
                                  ("variant", "seed", "best_validation_mse",
                                   "best_epoch", "training_wall_sec")}), flush=True)
            except Exception as exc:
                failures.append({"job": futures[future], "error": repr(exc)})
                print(json.dumps(failures[-1]), flush=True)
    if failures:
        raise RuntimeError(f"V64 training incomplete: {failures}")


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def freeze():
    cfg, _ = checked()
    file = RUN / "holdout_lock.json"
    if file.exists():
        raise FileExistsError(file)
    records = []
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            folder = RUN / variant / str(seed)
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["status"] != "GYPJ_V64_READOUT_TRAINED_VALIDATION_SELECTED" or
                    metrics["source_hashes"]["lock"] != sha(LOCK) or
                    metrics["source_hashes"]["checkpoint"] != sha(checkpoint)):
                raise ValueError("V64 incomplete frozen checkpoints")
            records.append({"variant": variant, "seed": seed, "checkpoint_sha256": sha(checkpoint),
                            "best_epoch": metrics["best_epoch"]})
    file.write_text(json.dumps({"status": "LOCKED_GYPJ_V64_NINE_CHECKPOINTS_HOLDOUT_UNREAD",
                                "config_sha256": sha(CONFIG), "training_lock_sha256": sha(LOCK),
                                "records": records, "holdout_used_for_selection": False}, indent=2) + "\n")
    return file


def generate():
    cfg, _ = checked()
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    freeze_lock = RUN / "holdout_lock.json"
    frozen = json.loads(freeze_lock.read_text())
    if frozen["status"] != "LOCKED_GYPJ_V64_NINE_CHECKPOINTS_HOLDOUT_UNREAD" or len(frozen["records"]) != 9:
        raise ValueError("V64 holdout models not frozen")
    q = np.random.default_rng(cfg["holdout_seed"]).uniform(-1, 1, (cfg["holdout_count"], 16))
    with ProcessPoolExecutor(max_workers=8) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                          [(SYSTEM, part) for part in np.array_split(q, 8)])))
    physics = make_system(SYSTEM)
    label_residual = np.asarray([np.linalg.norm(physics.residual(s, parameter)) /
                                 math.sqrt(physics.state_dimension)
                                 for s, parameter in zip(z, q)])
    if z.shape != (len(q), 529) or label_residual.max() > 1e-8:
        raise ValueError("V64 solver labels invalid")
    raw, *_ = system_arrays(SYSTEM)
    fresh = row_hashes(q)
    overlap = {k: len(fresh & row_hashes(raw["q"][raw[k].astype(int)]))
               for k in ("train", "val", "test")}
    for path in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(path, allow_pickle=False) as data:
            if "q" in data and data["q"].ndim == 2 and data["q"].shape[1] == 16:
                overlap[str(path.relative_to(ROOT))] = len(fresh & row_hashes(data["q"]))
    if any(overlap.values()) or len(fresh) != len(q):
        raise ValueError("V64 holdout input overlap")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    quality = {"status": "PASS_GYPJ_V64_HEAT_SOLVER_LABELS_UNEVALUATED",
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
    if (quality["status"] != "PASS_GYPJ_V64_HEAT_SOLVER_LABELS_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or
            quality["holdout_lock_sha256"] != sha(freeze_lock) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V64 holdout source differs")
    with np.load(labels, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    raw, *_ = system_arrays(SYSTEM)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system(SYSTEM)
    lookup = {(r["variant"], r["seed"]): r for r in frozen["records"]}
    torch.set_num_threads(4)
    rows = []
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            checkpoint = RUN / variant / str(seed) / "checkpoint.pt"
            if sha(checkpoint) != lookup[(variant, seed)]["checkpoint_sha256"]:
                raise ValueError("V64 frozen model changed")
            net = network(variant, seed)
            net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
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
    report = {"status": "GYPJ_V64_HEAT_READOUT_ALL_ARMS_EVALUATED",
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
    parser.add_argument("--workers", type=int, default=6)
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
