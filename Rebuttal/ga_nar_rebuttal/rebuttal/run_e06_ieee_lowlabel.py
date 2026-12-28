"""Prospective low-label same-DeepONet study with train-only NRGD targets."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import (
    ROOT, make_network, sha, shuffle_order, state_sha, system_arrays)


CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_v1.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_indices_v1.npz"
STATUS = "E06_IEEE_LOWLABEL_JOINT_OPERATOR_TRAINED_HOLDOUT_UNREAD"


def prepare(manifest_path: Path):
    if manifest_path.exists() or INDICES.exists():
        raise FileExistsError("low-label manifest or subset already exists")
    config = json.loads(CONFIG.read_text())
    raw, centers, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    train = raw["train"].astype(int)
    selected = np.random.default_rng(config["supervised_subset_seed"]).permutation(train)
    subset = np.sort(selected[:config["supervised_train_count"]])
    if (len(np.unique(subset)) != config["supervised_train_count"] or
            not np.isin(subset, train).all() or
            np.intersect1d(subset, raw["val"]).size or
            np.intersect1d(subset, raw["test"]).size):
        raise ValueError("low-label subset overlaps validation or test")
    INDICES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INDICES, train_indices=subset)
    jobs = []
    for seed in config["seeds"]:
        base = make_network("ieee118_acpf", "original", seed, raw, projector)
        physics = make_network("ieee118_acpf", "physics", seed, raw, projector)
        generic = make_network("ieee118_acpf", "generic", seed, raw, projector)
        initial_sha = state_sha(base.state_dict())
        if (initial_sha != state_sha(physics.backbone.state_dict()) or
                initial_sha != state_sha(generic.backbone.state_dict()) or
                sum(p.numel() for p in physics.modulator.parameters()) !=
                sum(p.numel() for p in generic.modulator.parameters())):
            raise ValueError("paired operator initialization or capacity differs")
        jobs.append({"seed": seed, "initial_backbone_sha256": initial_sha,
                     "original_trainable_parameters": sum(p.numel() for p in base.parameters()),
                     "adapter_parameters": sum(p.numel() for p in physics.modulator.parameters())})
    manifest = {"status": "LOCKED_E06_IEEE_LOWLABEL_SAME_BACKBONE_MATRIX",
                "config": config, "jobs": jobs,
                "source_hashes": {"config": sha(CONFIG), "indices": sha(INDICES),
                                  "dataset": sha(dataset), "geometry": sha(geometry),
                                  "runner": sha(Path(__file__)),
                                  "joint_model_factory": sha(ROOT / "rebuttal/run_e06_joint_operator.py"),
                                  "wrapper": sha(ROOT / "rebuttal/operator_backbone_ganar.py")},
                "test_or_holdout_used_for_selection": False,
                "geometry_gate_certified": False,
                "scope": config["scope"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(manifest_path: Path, output: Path, mode: str, seed: int, device: str):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("deterministic CuBLAS workspace is required")
    manifest = json.loads(manifest_path.read_text())
    config = manifest["config"]
    if mode not in config["modes"] or seed not in config["seeds"]:
        raise ValueError("unregistered low-label job")
    source_checks = (("config", CONFIG), ("indices", INDICES),
                     ("runner", Path(__file__)),
                     ("joint_model_factory", ROOT / "rebuttal/run_e06_joint_operator.py"),
                     ("wrapper", ROOT / "rebuttal/operator_backbone_ganar.py"))
    if any(manifest["source_hashes"][key] != sha(path) for key, path in source_checks):
        raise ValueError("low-label source code/config changed")
    folder = output / mode / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, centers, rho, pi, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (manifest["source_hashes"]["dataset"] != sha(dataset) or
            manifest["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("physical source changed")
    with np.load(INDICES, allow_pickle=False) as values:
        subset = values["train_indices"].astype(int)
    if len(subset) != config["supervised_train_count"] or not np.isin(subset, raw["train"]).all():
        raise ValueError("locked train subset invalid")
    job, = (row for row in manifest["jobs"] if row["seed"] == seed)
    network = make_network("ieee118_acpf", mode, seed, raw, projector)
    state = (network.state_dict() if mode == "original" else network.backbone.state_dict())
    if state_sha(state) != job["initial_backbone_sha256"]:
        raise ValueError("paired operator initialization changed")
    torch.manual_seed(2026110950 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    network = network.to(device).float()
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    xv = torch.as_tensor(x[raw["val"].astype(int)], device=device)
    yv = torch.as_tensor(y[raw["val"].astype(int)], device=device)
    xc = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float32),
                         device=device)
    if mode == "generic":
        order = shuffle_order("ieee118_acpf", seed, len(centers))
        rho, pi = rho[order], pi[order]
    rho_t = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW((p for p in network.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=config["lr_min"])
    def val_mse():
        network.eval()
        with torch.no_grad():
            return float(np.mean([((network(xv[start:start+256]) - yv[start:start+256])
                                   .square().mean().item())
                                  for start in range(0, len(xv), 256)]))
    best, best_epoch = val_mse(), -1
    best_state = {key: value.detach().cpu().clone()
                  for key, value in network.state_dict().items()}
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order_ids = np.random.default_rng(seed * 1000003 + epoch).permutation(len(subset))
        geo_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        network.train()
        for step, start in enumerate(range(0, len(subset), config["batch_size"])):
            ids = subset[order_ids[start:start+config["batch_size"]]]
            xb = torch.as_tensor(x[ids], device=device)
            yb = torch.as_tensor(y[ids], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = network(xb)
            loss = (prediction - yb).square().mean()
            if mode != "original":
                geo_ids = geo_order[(np.arange(config["geometry_batch_size"])
                                     + step * config["geometry_batch_size"]) % len(centers)]
                _, aux = network(xc[geo_ids], return_aux=True)
                loss = (loss
                        + config["lambda_rho"] * (aux["rho"] - rho_t[geo_ids]).square().mean()
                        + config["lambda_pi"] * .5 * (aux["pi"].clamp_min(0).sqrt()
                          - pi_t[geo_ids].clamp_min(0).sqrt()).square().sum(dim=-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite low-label training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in network.parameters() if p.requires_grad), 1.0)
            optimizer.step()
        scheduler.step()
        value = val_mse()
        if value < best:
            best, best_epoch = value, epoch
            best_state = {name: parameter.detach().cpu().clone()
                          for name, parameter in network.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "mode": mode, "seed": seed,
                "status": STATUS}, checkpoint)
    report = {"status": STATUS, "mode": mode, "seed": seed,
              "best_validation_mse": best, "best_epoch": best_epoch,
              "epochs_completed": epoch + 1,
              "training_wall_sec": time.perf_counter() - started,
              "supervised_train_count": len(subset),
              "geometry_center_count": len(centers),
              "trainable_parameters": sum(p.numel() for p in network.parameters()
                                          if p.requires_grad),
              "manifest_sha256": sha(manifest_path),
              "checkpoint_sha256": sha(checkpoint),
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "scope": manifest["scope"]}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("original", "physics", "generic"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["jobs"])}))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode and --seed are required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.mode,
                       args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse",
                           "best_epoch", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()
