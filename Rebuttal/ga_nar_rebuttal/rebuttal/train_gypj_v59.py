"""Post-V58 matched Heat DeepONet repair and Kuramoto 2D FNO training."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from rebuttal.gypj_v59_fno2d import KuramotoFNO2D, KuramotoFNO2DWithGANR, real_parameters
from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR
from rebuttal.run_e06_deeponet_h7 import PairedDeepONet
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.train_gypj_missing_backbones_v58 import DEEPNET, DEEPNET_CONFIG, TARGETS, targets

CONFIG = ROOT / "configs/gypj_heat_deeponet_kuramoto_fno2d_v59.json"
LOCK = ROOT / "configs/gypj_heat_deeponet_kuramoto_fno2d_locked_v59.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_DEEPONET_KURAMOTO_FNO2D_V59"


def config():
    cfg = json.loads(CONFIG.read_text())
    if (cfg["status"] != "PRESPECIFIED_POST_V58_GYPJ_V59_BEFORE_NEW_HOLDOUT" or
            cfg["cells"] != ["nonlinear_heat_fem/deeponet", "kuramoto64/fno2d"] or
            cfg["variants"] != ["original", "physical", "rank_matched_random"] or
            cfg["seeds"] != [0, 1, 2] or
            cfg["test_or_holdout_used_for_training_or_selection"] or
            not cfg["holdout"]["generated_after_all_checkpoints_frozen"]):
        raise ValueError("V59 protocol differs")
    return cfg


def heat_original(seed):
    raw, *_ = system_arrays("nonlinear_heat_fem")
    job, = (j for j in json.loads(DEEPNET_CONFIG.read_text())["jobs"]
            if j["system"] == "nonlinear_heat_fem" and j["seed"] == seed)
    net = PairedDeepONet(16, 529, "softplus", job["width"], job["rank"])
    file = DEEPNET / str(seed) / "checkpoint.pt"
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net, file


def model(system, variant, seed):
    cfg = config()
    if system == "nonlinear_heat_fem":
        base, _ = heat_original(seed)
        if variant == "original":
            return base
        _, _, _, _, projector = targets(system, variant, seed)
        torch.manual_seed(2026115900 + seed)
        return PairedDeepONetWithGANR(base, projector,
                                      adapter_scale=cfg["heat"]["adapter_scale"])
    if system != "kuramoto64":
        raise ValueError(system)
    torch.manual_seed(2026115950 + seed)
    base = KuramotoFNO2D(width=cfg["kuramoto"]["channels"])
    if variant == "original":
        return base
    _, _, _, pi, projector = targets(system, variant, seed)
    torch.manual_seed(2026115960 + seed)
    return KuramotoFNO2DWithGANR(base, projector, float(pi[:, 0].mean()),
                                  scale=cfg["kuramoto"]["adapter_scale"])


def files():
    cfg = config()
    return {"config": CONFIG, "runner": Path(__file__),
            "fno2d_model": ROOT / "rebuttal/gypj_v59_fno2d.py",
            "heat_wrapper": ROOT / "rebuttal/operator_backbone_ganar_kuramoto.py",
            "centered_modulator": ROOT / "rebuttal/operator_backbone_ganar_centered_pi.py",
            "heat_data": system_arrays("nonlinear_heat_fem")[5],
            "kuramoto_data": system_arrays("kuramoto64")[5],
            "heat_targets": TARGETS["nonlinear_heat_fem"],
            "kuramoto_targets": TARGETS["kuramoto64"],
            "heat_original_config": DEEPNET_CONFIG,
            **{f"heat_original_{seed}": DEEPNET / str(seed) / "checkpoint.pt"
               for seed in cfg["seeds"]}}


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    records = []
    for system in ("nonlinear_heat_fem", "kuramoto64"):
        raw, *_ = system_arrays(system)
        for seed in cfg["seeds"]:
            nets = {variant: model(system, variant, seed)
                    for variant in cfg["variants"]}
            original_sha = state_sha(nets["original"].state_dict())
            if (state_sha(nets["physical"].backbone.state_dict()) != original_sha or
                    state_sha(nets["rank_matched_random"].backbone.state_dict()) != original_sha or
                    real_parameters(nets["physical"]) !=
                    real_parameters(nets["rank_matched_random"])):
                raise ValueError(f"V59 paired backbone/capacity mismatch: {system}/{seed}")
            for variant in cfg["variants"][1:]:
                ids, centers, rho, pi, projector = targets(system, variant, seed)
                if (not np.array_equal(centers, raw["q"][ids]) or
                        not np.isin(ids, raw["train"]).all() or
                        rho.shape != (len(ids),) or pi.shape != (len(ids), 2) or
                        abs(float(np.trace(projector)) -
                            (3 if system == "nonlinear_heat_fem" else 1)) > 1e-8):
                    raise ValueError(f"V59 train-only target invalid: {system}/{variant}/{seed}")
            records.append({"system": system, "seed": seed,
                            "initial_backbone_sha256": original_sha,
                            "physical_parameters": real_parameters(nets["physical"]),
                            "random_parameters": real_parameters(nets["rank_matched_random"])})
    result = {"status": "LOCKED_GYPJ_V59_BEFORE_TRAINING_AND_HOLDOUT",
              "config": cfg, "records": records,
              "source_hashes": {key: sha(path) for key, path in files().items()},
              "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(result, indent=2) + "\n")
    return result


def checked():
    cfg = config()
    lock = json.loads(LOCK.read_text())
    if (lock["status"] != "LOCKED_GYPJ_V59_BEFORE_TRAINING_AND_HOLDOUT" or
            lock["config"] != cfg or len(lock["records"]) != 6 or
            any(lock["source_hashes"][key] != sha(path) for key, path in files().items())):
        raise ValueError("V59 source lock differs")
    return cfg, lock


def train(system, variant, seed):
    cfg, lock = checked()
    if system not in ("nonlinear_heat_fem", "kuramoto64") or variant not in cfg["variants"] or seed not in cfg["seeds"]:
        raise ValueError("V59 unregistered job")
    if system == "nonlinear_heat_fem" and variant == "original":
        raise ValueError("V59 Heat original is the frozen pretrained reference")
    folder = RUN / system / variant / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, *_ = system_arrays(system)
    row, = (r for r in lock["records"] if r["system"] == system and r["seed"] == seed)
    net = model(system, variant, seed)
    base = net if variant == "original" else net.backbone
    if state_sha(base.state_dict()) != row["initial_backbone_sha256"]:
        raise ValueError("V59 initial backbone changed")
    torch.set_num_threads(2)
    device = "cpu"
    net = net.to(device).float()
    spec = cfg["heat" if system == "nonlinear_heat_fem" else "kuramoto"]
    train_ids = raw["train"].astype(int)
    val_ids = raw["val"].astype(int)
    x = torch.as_tensor((raw["q"] - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32)
    y = torch.as_tensor((raw["z"] - raw["z_mean"]) / raw["z_scale"], dtype=torch.float32)
    if variant != "original":
        _, centers, rho, pi, _ = targets(system, variant, seed)
        xc = torch.as_tensor((centers - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32)
        rt = torch.as_tensor(rho, dtype=torch.float32)
        pt = torch.as_tensor(pi, dtype=torch.float32)
    params = list(net.modulator.parameters()) if system == "nonlinear_heat_fem" else [
        p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=spec["learning_rate"],
                                  weight_decay=spec["weight_decay"])

    def validate():
        net.eval()
        with torch.no_grad():
            return float(np.mean([((net(x[ids]) - y[ids]).square().mean().item())
                                  for ids in np.array_split(val_ids, 4)]))

    best, best_epoch = validate(), -1
    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    started = time.perf_counter()
    epochs = spec.get("adapter_epochs", spec.get("epochs"))
    for epoch in range(epochs):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(train_ids)
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(
            len(xc) if variant != "original" else 1)
        net.train()
        for step, start in enumerate(range(0, len(order), spec["batch_size"])):
            ids = order[start:start + spec["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = (net(x[ids]) - y[ids]).square().mean()
            if variant != "original":
                cids = center_order[(np.arange(spec["geometry_batch_size"]) +
                                     step * spec["geometry_batch_size"]) % len(xc)]
                _, aux = net(xc[cids], return_aux=True)
                loss = (loss + spec["rho_loss_weight"] * (aux["rho"] - rt[cids]).square().mean()
                        + spec["pi_loss_weight"] * .5 *
                        (aux["pi"].clamp_min(0).sqrt() - pt[cids].clamp_min(0).sqrt())
                        .square().sum(-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"V59 nonfinite loss: {system}/{variant}/{seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        value = validate()
        if value < best:
            best, best_epoch = value, epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if system == "nonlinear_heat_fem" and epoch - best_epoch >= 60:
            break
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": state, "system": system, "variant": variant,
                "seed": seed, "status": "GYPJ_V59_FROZEN_TRAINING"}, checkpoint)
    report = {"status": "GYPJ_V59_FROZEN_TRAINING", "system": system,
              "variant": variant, "seed": seed, "best_validation_mse": best,
              "best_epoch": best_epoch, "epochs_completed": epoch + 1,
              "trainable_real_parameters": real_parameters(net),
              "training_wall_sec": time.perf_counter() - started,
              "source_hashes": {"lock": sha(LOCK), "checkpoint": sha(checkpoint)},
              "test_or_holdout_used_for_selection": False}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def one(job):
    return train(*job)


def launch(workers):
    cfg, _ = checked()
    jobs = [(system, variant, seed)
            for system in ("nonlinear_heat_fem", "kuramoto64")
            for variant in (cfg["variants"][1:] if system == "nonlinear_heat_fem" else cfg["variants"])
            for seed in cfg["seeds"]]
    pending = [job for job in jobs if not (RUN / job[0] / job[1] / str(job[2]) / "metrics.json").exists()]
    print(json.dumps({"jobs": len(jobs), "pending": len(pending)}), flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(one, job): job for job in pending}
        for future in as_completed(future_map):
            try:
                result = future.result()
                print(json.dumps({k: result[k] for k in
                                  ("system", "variant", "seed", "best_validation_mse",
                                   "best_epoch", "training_wall_sec")}), flush=True)
            except Exception as exc:
                failures.append({"job": future_map[future], "error": repr(exc)})
                print(json.dumps(failures[-1]), flush=True)
    if failures:
        raise RuntimeError(f"V59 training incomplete: {failures}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    result = prepare() if args.prepare else launch(args.workers)
    print(json.dumps({"status": result.get("status", "V59_TRAINING_COMPLETE")}), flush=True)


if __name__ == "__main__":
    main()
