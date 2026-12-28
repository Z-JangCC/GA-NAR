"""Jointly train original/operator-GANR/generic on paired operator backbones."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.operator_backbone_ganar import DeepONetWithGANR, HeatFNOWithGANR
from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR
from rebuttal.run_e06_deeponet_h7 import PairedDeepONet
from rebuttal.run_e06_fno_h7 import PairedHeatFNO
from rebuttal.run_e06_same_backbone import (
    ROOT, SOURCE, VARIANTS, generic_projector, load_arrays, sha, target_order)
from rebuttal.run_e06_same_backbone_kuramoto import (
    arrays as kuramoto_arrays, permutation as kuramoto_order,
    random_projector as kuramoto_projector)
from rebuttal.run_e06_v10_discrete_deeponet import DiscreteDeepONet


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
MODES = ("original", "physics", "generic")
SEEDS = (0, 1, 2)
STATUS = "E06_JOINT_OPERATOR_TRAINED_HOLDOUT_UNREAD_EXPLORATORY"


def state_sha(state: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        array = value.detach().cpu().contiguous().numpy()
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def warm_anchor_path(system: str, seed: int) -> Path | None:
    if system == "ieee118_acpf":
        return None
    activation = "relu" if system == "kuramoto64" else "softplus"
    return SOURCE / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"


def system_arrays(system: str):
    if system == "kuramoto64":
        raw, centers, rho, pi, projector = kuramoto_arrays()
        data_path = SOURCE / "data_store/processed/kuramoto64/dataset.npz"
        geometry_path = SOURCE / "data_store/geometry/kuramoto64/geometry.npz"
        meta_path = SOURCE / "data_store/geometry/kuramoto64/geometry.json"
    else:
        raw, centers, rho, pi, projector = load_arrays(system)
        if system == "ieee118_acpf":
            data_path = ROOT / "data_store/processed/ieee118_acpf_v2/dataset.npz"
            geometry_path = ROOT / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz"
            meta_path = None
        else:
            data_path = SOURCE / "data_store/processed/nonlinear_heat_fem/dataset.npz"
            geometry_path = SOURCE / "data_store/geometry/nonlinear_heat_fem/geometry.npz"
            meta_path = SOURCE / "data_store/geometry/nonlinear_heat_fem/geometry.json"
    return raw, centers, rho, pi, projector, data_path, geometry_path, meta_path


def initial_backbone(system: str, seed: int, raw: dict):
    torch.manual_seed(2026110920 + 100 * SYSTEMS.index(system) + seed)
    if system == "ieee118_acpf":
        backbone = DiscreteDeepONet(410, 192)
    elif system == "kuramoto64":
        backbone = PairedDeepONet(63, 63, "relu", width=284, rank=96)
    else:
        backbone = PairedHeatFNO(16, 529, raw["q_mean"], raw["q_scale"], width=20)
    warm = warm_anchor_path(system, seed)
    if warm is not None:
        state = torch.load(warm, map_location="cpu", weights_only=False)["state_dict"]
        backbone.anchor.load_state_dict(state, strict=True)
    return backbone


def random_projector(system: str, projector: np.ndarray, seed: int):
    return (kuramoto_projector(projector, seed) if system == "kuramoto64" else
            generic_projector(projector, system, seed))


def shuffle_order(system: str, seed: int, n: int):
    return (kuramoto_order(seed, n) if system == "kuramoto64" else
            target_order(system, seed, n))


def make_network(system: str, mode: str, seed: int, raw: dict,
                 physical_projector: np.ndarray):
    backbone = initial_backbone(system, seed, raw)
    if mode == "original":
        return backbone
    torch.manual_seed(2026110930 + 100 * SYSTEMS.index(system) + seed)
    projector = (physical_projector if mode == "physics" else
                 random_projector(system, physical_projector, seed))
    klass = (DeepONetWithGANR if system == "ieee118_acpf" else
             PairedDeepONetWithGANR if system == "kuramoto64" else
             HeatFNOWithGANR)
    network = klass(backbone, projector)
    # The operator is jointly optimized in this cohort, unlike the earlier
    # frozen-backbone plug-in study.
    for parameter in network.backbone.parameters():
        if not (hasattr(network.backbone, "anchor") and
                any(parameter is anchor_parameter for anchor_parameter in
                    network.backbone.anchor.parameters())):
            parameter.requires_grad_(True)
    return network


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    assets = {"runner": Path(__file__),
              "deeponet_wrapper": Path(__file__).with_name("operator_backbone_ganar.py"),
              "kuramoto_wrapper": Path(__file__).with_name("operator_backbone_ganar_kuramoto.py")}
    jobs = []
    for system in SYSTEMS:
        raw, centers, rho, pi, projector, dataset, geometry, meta = system_arrays(system)
        assets[f"{system}:dataset"] = dataset
        assets[f"{system}:geometry"] = geometry
        if meta:
            assets[f"{system}:geometry_meta"] = meta
        for seed in SEEDS:
            warm = warm_anchor_path(system, seed)
            if warm:
                assets[f"{system}:warm:{seed}"] = warm
            base = make_network(system, "original", seed, raw, projector)
            physical = make_network(system, "physics", seed, raw, projector)
            generic = make_network(system, "generic", seed, raw, projector)
            baseline_sha = state_sha(base.state_dict())
            if (baseline_sha != state_sha(physical.backbone.state_dict()) or
                    baseline_sha != state_sha(generic.backbone.state_dict())):
                raise ValueError("paired operator initialization differs")
            physical_adapter = sum(p.numel() for p in physical.modulator.parameters())
            generic_adapter = sum(p.numel() for p in generic.modulator.parameters())
            if physical_adapter != generic_adapter or not all(
                torch.equal(a, b) for a, b in
                zip(physical.modulator.parameters(), generic.modulator.parameters())):
                raise ValueError("physics and generic adapters differ at initialization")
            jobs.append({"system": system, "seed": seed,
                         "initial_backbone_state_sha256": baseline_sha,
                         "baseline_trainable_parameters": sum(p.numel() * (2 if p.is_complex() else 1)
                                                              for p in base.parameters() if p.requires_grad),
                         "adapter_trainable_parameters": physical_adapter,
                         "generic_projector_sha256": hashlib.sha256(
                             np.ascontiguousarray(random_projector(system, projector, seed)).view(np.uint8)).hexdigest(),
                         "target_permutation_sha256": hashlib.sha256(
                             np.ascontiguousarray(shuffle_order(system, seed, len(centers))).view(np.uint8)).hexdigest()})
    report = {"status": "LOCKED_E06_JOINT_SAME_BACKBONE_OPERATOR_MATRIX",
              "systems": list(SYSTEMS), "seeds": list(SEEDS), "modes": list(MODES),
              "jobs": jobs, "epochs": {"ieee118_acpf": 200,
                                         "kuramoto64": 400,
                                         "nonlinear_heat_fem": 400},
              "batch_size": 256, "geometry_batch_size": 64, "patience": 50,
              "optimizer": "AdamW", "learning_rate": .001,
              "weight_decay": 1e-5, "lr_min": 1e-5,
              "lambda_rho": .01, "lambda_pi": .0001,
              "physics_loss_weight": 0.0,
              "validation_selection": "standardized MSE including epoch-0 model",
              "source_hashes": {name: sha(file) for name, file in assets.items()},
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "scope": "Joint training on same initial operator backbone and identical trainable adapter capacity. Submitted Appendix J gate remains unresolved; all variants, systems and seeds are retained."}
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def train(manifest_path: Path, out: Path, system: str, mode: str,
          seed: int, device: str):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    manifest = json.loads(manifest_path.read_text())
    if system not in SYSTEMS or mode not in MODES or seed not in SEEDS:
        raise ValueError("unregistered joint operator job")
    for name, path in (("runner", Path(__file__)),
                       ("deeponet_wrapper", Path(__file__).with_name("operator_backbone_ganar.py")),
                       ("kuramoto_wrapper", Path(__file__).with_name("operator_backbone_ganar_kuramoto.py"))):
        if sha(path) != manifest["source_hashes"][name]:
            raise ValueError("code changed after prelock")
    folder = out / system / mode / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    job, = (row for row in manifest["jobs"]
            if row["system"] == system and row["seed"] == seed)
    raw, centers, rho, pi, projector, dataset, geometry, meta = system_arrays(system)
    if (sha(dataset) != manifest["source_hashes"][f"{system}:dataset"] or
            sha(geometry) != manifest["source_hashes"][f"{system}:geometry"] or
            (meta and sha(meta) != manifest["source_hashes"][f"{system}:geometry_meta"])):
        raise ValueError("physical dataset or geometry changed")
    warm = warm_anchor_path(system, seed)
    if warm and sha(warm) != manifest["source_hashes"][f"{system}:warm:{seed}"]:
        raise ValueError("paired PM anchor changed")
    if state_sha(initial_backbone(system, seed, raw).state_dict()) != job["initial_backbone_state_sha256"]:
        raise ValueError("initial operator weights changed")
    torch.manual_seed(2026110940 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    network = make_network(system, mode, seed, raw, projector).to(device).float()
    if mode == "original":
        if state_sha(network.state_dict()) != job["initial_backbone_state_sha256"]:
            raise ValueError("original initial state changed")
    elif state_sha(network.backbone.state_dict()) != job["initial_backbone_state_sha256"]:
        raise ValueError("adapted initial backbone state changed")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    train_ids = raw["train"].astype(int)
    val_ids = raw["val"].astype(int)
    center_x = torch.as_tensor(((centers - raw["q_mean"]) /
                                raw["q_scale"]).astype(np.float32), device=device)
    rho = (rho if mode != "generic" else rho[shuffle_order(system, seed, len(centers))])
    pi = (pi if mode != "generic" else pi[shuffle_order(system, seed, len(centers))])
    rho_t = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    optimizer = torch.optim.AdamW((p for p in network.parameters() if p.requires_grad),
                                  lr=manifest["learning_rate"],
                                  weight_decay=manifest["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=manifest["epochs"][system], eta_min=manifest["lr_min"])
    def validation_mse():
        network.eval()
        with torch.no_grad():
            return float(np.mean([((network(xv[start:start+256])
                                   - yv[start:start+256]).square().mean().item())
                                  for start in range(0, len(xv), 256)]))
    best = validation_mse()
    best_epoch = -1
    best_state = {key: value.detach().cpu().clone()
                  for key, value in network.state_dict().items()}
    started = time.perf_counter()
    for epoch in range(manifest["epochs"][system]):
        train_order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train_ids))
        geometry_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        network.train()
        for step, start in enumerate(range(0, len(train_ids), manifest["batch_size"])):
            indices = train_ids[train_order[start:start+manifest["batch_size"]]]
            xb = torch.as_tensor(x[indices], device=device)
            yb = torch.as_tensor(y[indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = network(xb)
            loss = (prediction - yb).square().mean()
            if mode != "original":
                ids = geometry_order[(np.arange(manifest["geometry_batch_size"])
                                      + step * manifest["geometry_batch_size"]) % len(centers)]
                _, aux = network(center_x[ids], return_aux=True)
                loss = (loss
                        + manifest["lambda_rho"] * (aux["rho"] - rho_t[ids]).square().mean()
                        + manifest["lambda_pi"] * .5 * (aux["pi"].clamp_min(0).sqrt()
                          - pi_t[ids].clamp_min(0).sqrt()).square().sum(dim=-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite joint operator loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in network.parameters() if p.requires_grad), 1.0)
            optimizer.step()
        scheduler.step()
        value = validation_mse()
        if value < best:
            best, best_epoch = value, epoch
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in network.state_dict().items()}
        elif epoch - best_epoch >= manifest["patience"]:
            break
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "mode": mode,
                "seed": seed, "status": STATUS}, checkpoint)
    report = {"status": STATUS, "system": system, "mode": mode,
              "seed": seed, "best_validation_mse": best,
              "best_epoch": best_epoch, "epochs_completed": epoch + 1,
              "training_wall_sec": time.perf_counter() - started,
              "initial_backbone_state_sha256": job["initial_backbone_state_sha256"],
              "trainable_parameters": sum(p.numel() * (2 if p.is_complex() else 1)
                                          for p in network.parameters() if p.requires_grad),
              "adapter_trainable_parameters": (job["adapter_trainable_parameters"]
                                                 if mode != "original" else 0),
              "checkpoint_sha256": sha(checkpoint),
              "manifest_sha256": sha(manifest_path),
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "scope": manifest["scope"]}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        report = prepare(args.manifest.resolve())
        print(json.dumps({"status": report["status"], "jobs": len(report["jobs"])}, indent=2))
    else:
        if args.out is None or args.system is None or args.mode is None or args.seed is None:
            parser.error("--out, --system, --mode and --seed are required")
        report = train(args.manifest.resolve(), args.out.resolve(), args.system,
                       args.mode, args.seed, args.device)
        print(json.dumps({key: report[key] for key in
                          ("status", "system", "mode", "seed", "best_validation_mse",
                           "best_epoch", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()
