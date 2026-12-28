"""Paired physical/random GANR plugins on frozen trained Kuramoto DeepONets."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.run_gypj_kuramoto_aligned_v29 import target_arrays, target_path
from rebuttal.verify_gypj_kuramoto_aligned_v29 import checkpoint as original_checkpoint

CONFIG = ROOT / "configs/gypj_e06_kuramoto_frozen_v31.json"
PARENT = ROOT / "configs/gypj_e06_joint_operator_locked_v1.json"
TARGET_AUDIT = ROOT / "audits/gypj_kuramoto_aligned_v29_target_verification.json"
TARGET_SUMMARY = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALIGNED_TARGETS_V29/summary.json"
V29 = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALIGNED_EVAL_V29/summary.json"
V30 = ROOT / "audits/gypj_kuramoto_v30_mechanism.json"
LOCK = ROOT / "configs/gypj_e06_kuramoto_frozen_locked_v31.json"
STATUS = "LOCKED_GYPJ_KURAMOTO_FROZEN_STRONG_BACKBONE_V31"


def make_adapter(bank, mode, seed, raw, scale):
    _, _, _, _, projector = target_arrays(bank, mode)
    backbone, original_metrics, original_file = original_checkpoint(bank, "original", seed, raw)
    torch.manual_seed(2026111160 + seed)
    network = PairedDeepONetWithGANR(backbone, projector, adapter_scale=scale)
    return network, original_metrics, original_file


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg, parent, audit, targets, v29, v30 = [json.loads(path.read_text()) for path in
        (CONFIG, PARENT, TARGET_AUDIT, TARGET_SUMMARY, V29, V30)]
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (cfg["status"] != "PRESPECIFIED_GYPJ_KURAMOTO_FROZEN_STRONG_BACKBONE_AFTER_V30" or
            cfg["bank_seeds"] != [101, 202, 303] or cfg["train_seeds"] != [0, 1, 2] or
            cfg["holdout_used_for_selection"] or not cfg["all_banks_reported"] or
            parent["status"] != "LOCKED_E06_JOINT_SAME_BACKBONE_OPERATOR_MATRIX" or
            audit["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGET_REPLAY" or
            targets["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGETS_READY" or
            v29["status"] != "GYPJ_KURAMOTO_ALIGNED_V29_HOLDOUT_EVALUATED_EXPLORATORY" or
            v30["status"] != "PASS_GYPJ_KURAMOTO_V30_VALIDATION_MODULATION_DIAGNOSTIC"):
        raise ValueError("V31 frozen Kuramoto source/protocol differs")
    records = []
    for seed in cfg["train_seeds"]:
        original, metrics, checkpoint = original_checkpoint(101, "original", seed, raw)
        if (metrics["manifest_sha256"] != sha(PARENT) or
                metrics["checkpoint_sha256"] != sha(checkpoint)):
            raise ValueError("V31 frozen original checkpoint differs")
        for bank in cfg["bank_seeds"]:
            physical, _, _ = make_adapter(bank, "physics", seed, raw, cfg["adapter_scale"])
            generic, _, _ = make_adapter(bank, "generic", seed, raw, cfg["adapter_scale"])
            if (state_sha(physical.backbone.state_dict()) != state_sha(original.state_dict()) or
                    state_sha(generic.backbone.state_dict()) != state_sha(original.state_dict()) or
                    not all(torch.equal(a, b) for a, b in zip(
                        physical.modulator.parameters(), generic.modulator.parameters())) or
                    sum(p.numel() for p in physical.modulator.parameters()) !=
                    sum(p.numel() for p in generic.modulator.parameters())):
                raise ValueError(f"V31 paired backbone/adapter differs: {bank}/{seed}")
            records.append({"bank": bank, "seed": seed,
                            "backbone_checkpoint_sha256": sha(checkpoint),
                            "backbone_state_sha256": state_sha(original.state_dict()),
                            "adapter_trainable_parameters": sum(p.numel() for p in physical.modulator.parameters()),
                            "physical_target_sha256": sha(target_path(bank, "physics")),
                            "random_target_sha256": sha(target_path(bank, "generic"))})
    report = {"status": STATUS, "config": cfg, "jobs": records,
              "source_hashes": {"config": sha(CONFIG), "parent": sha(PARENT),
                                "target_audit": sha(TARGET_AUDIT),
                                "target_summary": sha(TARGET_SUMMARY),
                                "v29_summary": sha(V29), "v30_mechanism": sha(V30),
                                "dataset": sha(dataset), "runner": sha(Path(__file__)),
                                "wrapper": sha(ROOT / "rebuttal/operator_backbone_ganar_kuramoto.py")},
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def train(bank, mode, seed, output, device):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("deterministic CuBLAS workspace required")
    lock = json.loads(LOCK.read_text())
    cfg = lock["config"]
    if (lock["status"] != STATUS or bank not in cfg["bank_seeds"] or
            mode not in ("physics", "generic") or seed not in cfg["train_seeds"] or
            lock["source_hashes"]["runner"] != sha(Path(__file__)) or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["target_audit"] != sha(TARGET_AUDIT)):
        raise ValueError("V31 frozen training lock differs")
    folder = output / str(bank) / mode / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if lock["source_hashes"]["dataset"] != sha(dataset):
        raise ValueError("V31 Kuramoto dataset differs")
    job, = (row for row in lock["jobs"] if row["bank"] == bank and row["seed"] == seed)
    if job[f"{'physical' if mode == 'physics' else 'random'}_target_sha256"] != sha(target_path(bank, mode)):
        raise ValueError("V31 target changed")
    ids, centers, rho, pi, projector = target_arrays(bank, mode)
    net, original_metrics, original_file = make_adapter(bank, mode, seed, raw, cfg["adapter_scale"])
    if (job["backbone_checkpoint_sha256"] != sha(original_file) or
            job["backbone_state_sha256"] != state_sha(net.backbone.state_dict()) or
            job["adapter_trainable_parameters"] != sum(p.numel() for p in net.modulator.parameters())):
        raise ValueError("V31 frozen initial model differs")
    torch.manual_seed(2026111170 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    net = net.to(device).float()
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    xc = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float32), device=device)
    rho_t = torch.as_tensor(rho, device=device, dtype=torch.float32)
    pi_t = torch.as_tensor(pi, device=device, dtype=torch.float32)
    val = raw["val"].astype(int)
    xv = torch.as_tensor(x[val], device=device)
    yv = torch.as_tensor(y[val], device=device)
    optimizer = torch.optim.AdamW(net.modulator.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])

    def val_mse():
        net.eval()
        with torch.no_grad():
            return float(np.mean([((net(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                  for i in range(0, len(xv), 256)]))

    best, best_epoch = val_mse(), -1
    best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
    started = time.perf_counter()
    epochs_completed = 0
    for epoch in range(cfg["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(raw["train"]))
        geometry_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        net.train()
        for step, begin in enumerate(range(0, len(raw["train"]), cfg["batch_size"])):
            train_ids = raw["train"][order[begin:begin+cfg["batch_size"]]].astype(int)
            geo_ids = geometry_order[(np.arange(cfg["geometry_batch_size"])
                                      + step * cfg["geometry_batch_size"]) % len(centers)]
            xb = torch.as_tensor(x[train_ids], device=device)
            yb = torch.as_tensor(y[train_ids], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = net(xb)
            _, aux = net(xc[geo_ids], return_aux=True)
            loss = ((prediction - yb).square().mean()
                    + cfg["lambda_rho"] * (aux["rho"] - rho_t[geo_ids]).square().mean()
                    + cfg["lambda_pi"] * .5 * (aux["pi"].clamp_min(0).sqrt()
                      - pi_t[geo_ids].clamp_min(0).sqrt()).square().sum(dim=-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("V31 nonfinite adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.modulator.parameters(), 1.0)
            optimizer.step()
        epochs_completed = epoch + 1
        score = val_mse()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "bank": bank, "mode": mode,
                "seed": seed, "status": STATUS}, checkpoint)
    report = {"status": STATUS, "bank": bank, "mode": mode, "seed": seed,
              "best_validation_mse": best, "best_epoch": best_epoch,
              "epochs_completed": epochs_completed,
              "training_wall_sec": time.perf_counter() - started,
              "trainable_parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
              "backbone_checkpoint_sha256": sha(original_file),
              "manifest_sha256": sha(LOCK), "checkpoint_sha256": sha(checkpoint),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--bank", type=int, choices=(101, 202, 303))
    parser.add_argument("--mode", choices=("physics", "generic"))
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
        print(json.dumps({"status": result["status"], "jobs": len(result["jobs"])}, indent=2))
    else:
        if args.bank is None or args.mode is None or args.seed is None or args.out is None:
            parser.error("--bank, --mode, --seed, --out required")
        result = train(args.bank, args.mode, args.seed, args.out.resolve(), args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "bank", "mode", "seed", "best_validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
