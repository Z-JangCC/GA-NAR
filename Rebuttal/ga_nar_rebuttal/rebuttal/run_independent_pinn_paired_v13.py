"""Train a strictly initialized three-way independent PINN comparison."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.independent_pinn_ieee_v10 import IndependentPINN, IndependentPINNWithGANR
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.run_e06_same_backbone import generic_projector
from rebuttal.torch_ieee_residual import IEEE118TorchResidual

CONFIG = ROOT / "configs/gypj_e06_independent_pinn_paired_v13.json"
MANIFEST = ROOT / "configs/gypj_e06_independent_pinn_paired_locked_v13.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
BASE_LAYERS = (("net.0", "input"), ("net.2", "hidden.0"),
               ("net.4", "hidden.1"), ("net.6", "hidden.2"),
               ("net.8", "output"))
STATUS = "LOCKED_E06_INDEPENDENT_PINN_THREE_WAY_V13"


def backbone_state(model):
    if isinstance(model, IndependentPINN):
        return model.state_dict()
    return {f"{old}.{key}": value for old, new in BASE_LAYERS
            for key, value in model.get_submodule(new).state_dict().items()}


def make_model(mode, seed, physical_projector, scale=0.005):
    torch.manual_seed(2026111070 + seed)
    base = IndependentPINN()
    if mode == "original":
        return base
    projector = (physical_projector if mode == "physical" else
                 generic_projector(physical_projector, "ieee118_acpf", seed))
    torch.manual_seed(2026111080 + seed)
    model = IndependentPINNWithGANR(projector, adapter_scale=scale)
    with torch.no_grad():
        for old, new in BASE_LAYERS:
            model.get_submodule(new).load_state_dict(base.get_submodule(old).state_dict())
    if state_sha(backbone_state(model)) != state_sha(backbone_state(base)):
        raise ValueError("PINN backbone initialization differs")
    return model


def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if config["status"] != "PRESPECIFIED_PINN_THREE_WAY_PAIR" or config["holdout_used_for_selection"]:
        raise ValueError("invalid paired PINN protocol")
    jobs = []
    for seed in config["seeds"]:
        base = make_model("original", seed, projector)
        physical = make_model("physical", seed, projector)
        generic = make_model("random_projector", seed, projector)
        if (state_sha(backbone_state(base)) != state_sha(backbone_state(physical)) or
                state_sha(backbone_state(base)) != state_sha(backbone_state(generic)) or
                not all(torch.equal(a, b) for a, b in zip(
                    physical.modulator.parameters(), generic.modulator.parameters()))):
            raise ValueError("paired PINN initial weights differ")
        jobs.append({"seed": seed, "initial_backbone_sha256": state_sha(backbone_state(base)),
                     "initial_adapter_sha256": state_sha(dict(physical.modulator.named_parameters())),
                     "original_parameters": sum(p.numel() for p in base.parameters()),
                     "augmented_parameters": sum(p.numel() for p in physical.parameters())})
    manifest = {"status": STATUS, "config": config, "jobs": jobs,
                "source_hashes": {"config": sha(CONFIG), "indices": sha(INDICES),
                                  "dataset": sha(dataset), "geometry": sha(geometry),
                                  "runner": sha(Path(__file__)),
                                  "model": sha(ROOT / "rebuttal/independent_pinn_ieee_v10.py"),
                                  "modulator": sha(ROOT / "rebuttal/operator_backbone_ganar.py"),
                                  "residual": sha(ROOT / "rebuttal/torch_ieee_residual.py")},
                "test_or_holdout_used_for_selection": False}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(path, out, mode, seed, device):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("deterministic CUDA workspace required")
    manifest = json.loads(path.read_text())
    cfg = manifest["config"]
    if manifest["status"] != STATUS or mode not in cfg["modes"] or seed not in cfg["seeds"]:
        raise ValueError("unregistered PINN three-way job")
    sources = {"config": CONFIG, "indices": INDICES,
               "runner": Path(__file__),
               "model": ROOT / "rebuttal/independent_pinn_ieee_v10.py",
               "modulator": ROOT / "rebuttal/operator_backbone_ganar.py",
               "residual": ROOT / "rebuttal/torch_ieee_residual.py"}
    if any(manifest["source_hashes"][key] != sha(file) for key, file in sources.items()):
        raise ValueError("PINN source changed after lock")
    folder = out / mode / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if manifest["source_hashes"]["dataset"] != sha(dataset) or manifest["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("PINN data changed after lock")
    with np.load(INDICES, allow_pickle=False) as saved:
        subset = saved["train_indices"].astype(int)
    if len(subset) != cfg["supervised_train_count"] or not np.isin(subset, raw["train"]).all():
        raise ValueError("PINN training subset changed")
    model = make_model(mode, seed, projector, cfg["adapter_scale"])
    job, = (row for row in manifest["jobs"] if row["seed"] == seed)
    if state_sha(backbone_state(model)) != job["initial_backbone_sha256"]:
        raise ValueError("initial PINN backbone differs")
    if mode != "original" and state_sha(dict(model.modulator.named_parameters())) != job["initial_adapter_sha256"]:
        raise ValueError("initial PINN adapter differs")
    torch.manual_seed(2026111090 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = model.to(device).float()
    physics = IEEE118TorchResidual(raw["retained_output_indices"], raw["removed_output_indices"],
                                    raw["fixed_output_values"]).to(device)
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    q = raw["q"].astype(np.float64)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val], device=device), torch.as_tensor(y[val], device=device)
    z_scale = torch.as_tensor(raw["z_scale"], device=device)
    z_mean = torch.as_tensor(raw["z_mean"], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["lr_min"])
    def val_mse():
        model.eval()
        with torch.no_grad():
            return float(np.mean([((model(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                  for i in range(0, len(xv), 256)]))
    best, best_epoch = val_mse(), -1
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    calls = 0
    started = time.perf_counter()
    for epoch in range(cfg["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(subset))
        model.train()
        for start in range(0, len(subset), cfg["batch_size"]):
            ids = subset[order[start:start + cfg["batch_size"]]]
            xb = torch.as_tensor(x[ids], device=device)
            yb = torch.as_tensor(y[ids], device=device)
            qb = torch.as_tensor(q[ids], dtype=torch.float64, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            physical = prediction.to(torch.float64) * z_scale + z_mean
            loss = ((prediction - yb).square().mean() + cfg["physics_loss_weight"] *
                    physics(physical, qb).square().mean())
            calls += 1
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PINN loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        score = val_mse()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "mode": mode, "seed": seed, "status": STATUS}, checkpoint)
    report = {"status": STATUS, "mode": mode, "seed": seed,
              "best_validation_mse": best, "best_epoch": best_epoch,
              "epochs_completed": epoch + 1, "training_wall_sec": time.perf_counter() - started,
              "trainable_parameters": sum(p.numel() for p in model.parameters()),
              "extra_residual_calls": calls, "manifest_sha256": sha(path),
              "checkpoint_sha256": sha(checkpoint),
              "test_or_holdout_used_for_selection": False}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("original", "physical", "random_projector"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["jobs"])}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode, --seed required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.mode, args.seed, args.device)
        print(json.dumps({"mode": result["mode"], "seed": result["seed"],
                          "best_validation_mse": result["best_validation_mse"]}, indent=2))

if __name__ == "__main__":
    main()
