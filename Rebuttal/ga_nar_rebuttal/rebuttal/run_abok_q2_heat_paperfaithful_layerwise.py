"""Train an active Eq. (11) layer-wise Heat/Softplus candidate from PM warm starts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedActivation
from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from rebuttal.model import PaperFaithfulGANR


EXPERIMENT = "ABOK_Q2_HEAT_PAPERFAITHFUL_LAYERWISE_V9"
SYSTEM = "nonlinear_heat_fem"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_backbone(model: PaperFaithfulGANR, pm: MatchedActivation) -> None:
    with torch.no_grad():
        model.backbone.stem.load_state_dict(pm.stem.state_dict(), strict=True)
        for block, norm, pm_block in zip(model.backbone.blocks, pm.norms, pm.blocks, strict=True):
            block.norm.load_state_dict(norm.state_dict(), strict=True)
            block.gate.load_state_dict(pm_block[0].state_dict(), strict=True)
            block.output.load_state_dict(pm_block[2].state_dict(), strict=True)
        model.backbone.output.load_state_dict(pm.output.state_dict(), strict=True)


def run_one(workspace: Path, config_path: Path, out: Path, seed: int, device: str) -> dict:
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    config = json.loads(config_path.read_text())
    release = workspace / config["source_release"]
    dataset_path = release / "data_store/processed" / SYSTEM / "dataset.npz"
    target_path = root / config["target_bank"]
    run_dir = out / str(seed)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        train, val, test = (data[name].astype(int) for name in ("train", "val", "test"))
    with np.load(target_path, allow_pickle=False) as target:
        centers, center_indices = target["centers"], target["center_indices"].astype(int)
        rho_target, pi_target, projector = target["rho"], target["pi"], target["projector"]
    if (len(center_indices) != config["geometry_centers"] or
            not np.isin(center_indices, train).all() or
            np.intersect1d(center_indices, val).size or np.intersect1d(center_indices, test).size or
            not np.array_equal(centers, q[center_indices])):
        raise ValueError("Heat target bank is not train-only")
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    physics = HeatFEMTorchResidual(z_mean, z_scale)
    x_center = x[center_indices]
    torch.manual_seed(20261109 + seed)
    np.random.seed(20261109 + seed)
    model = PaperFaithfulGANR(x.shape[1], y.shape[1], projector, "softplus",
                              hidden_dim=config["hidden_dim"], ff_width=config["ff_width"],
                              layers=config["layers"], adapter_scale=config["adapter_scale"],
                              highway_seed=20261109 + seed,
                              learnable_layer_scale=config.get("learnable_layer_scale", False)).float()
    pm_path = release / "ganar_lw_independent/results" / SYSTEM / "pm_softplus" / str(seed) / "checkpoint.pt"
    pm = MatchedActivation(x.shape[1], y.shape[1], "softplus", ff_width=config["ff_width"])
    pm.load_state_dict(torch.load(pm_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    copy_backbone(model, pm)
    if config.get("freeze_warm_backbone", False):
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
    model.to(torch.device(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    x_val = torch.as_tensor(x[val], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(y[val], dtype=torch.float32, device=device)
    q_val = torch.as_tensor(q[val], dtype=torch.float32, device=device)
    x_center_t = torch.as_tensor(x_center, dtype=torch.float32, device=device)
    rho_t = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pi_t = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(center_indices))
        model.train()
        for step, start in enumerate(range(0, len(order), config["batch_size"])):
            ids = train[order[start:start + config["batch_size"]]]
            xb = torch.as_tensor(x[ids], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[ids], dtype=torch.float32, device=device)
            qb = torch.as_tensor(q[ids], dtype=torch.float32, device=device)
            begin = (step * config["geometry_batch_size"]) % len(center_order)
            gids = np.resize(center_order[begin:begin + config["geometry_batch_size"]], config["geometry_batch_size"])
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            _, aux = model(x_center_t[gids], return_aux=True)
            mse = (pred - yb).square().mean()
            physical_loss = physics(pred, qb).square().mean()
            rho_loss = (aux["rho"] - rho_t[gids]).square().mean()
            pi_loss = .5 * (torch.sqrt(aux["pi"].clamp_min(0)) - torch.sqrt(pi_t[gids].clamp_min(0))).square().sum(dim=-1).mean()
            loss = (mse + config["physics_weight"] * physical_loss +
                    config["rho_loss_weight"] * rho_loss + config["pi_loss_weight"] * pi_loss)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite layer-wise loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prediction = model(x_val)
            val_mse = float((val_prediction - y_val).square().mean().cpu())
            val_physics = float(physics(val_prediction, q_val).square().mean().cpu())
        selection_score = val_mse + config.get("validation_physics_selection_weight", 0.0) * val_physics
        if selection_score < best_val:
            best_val, best_epoch = selection_score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("no layer-wise checkpoint")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": SYSTEM, "seed": seed,
                "status": EXPERIMENT}, checkpoint)
    metrics = {"status": EXPERIMENT, "system": SYSTEM, "seed": seed,
               "best_validation_mse": best_val, "best_epoch": best_epoch,
               "epochs_completed": epoch + 1, "training_wall_sec": time.perf_counter() - started,
               "train_count": len(train), "validation_count": len(val),
               "geometry_target_count": len(center_indices),
               "test_used_for_selection": False, "paper_faithful_result": False,
               "geometry_gate_certified": False, "config_sha256": sha(config_path),
               "dataset_sha256": sha(dataset_path), "target_sha256": sha(target_path),
               "pm_checkpoint_sha256": sha(pm_path), "checkpoint_sha256": sha(checkpoint),
               "active_layerwise_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "claim_boundary": config["scope"]}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    global EXPERIMENT
    EXPERIMENT = config["protocol_id"]
    if args.seed not in config["train_seeds"]:
        raise ValueError("layer-wise protocol changed")
    print(json.dumps(run_one(args.workspace.resolve(), args.config.resolve(), args.out.resolve(), args.seed, args.device), indent=2))


if __name__ == "__main__":
    main()
