"""Train exploratory layer-wise candidates on Kuramoto and Heat real data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_e06_deeponet_h7 import sha
from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from ganar_lw_independent.physics_torch_kuramoto import KuramotoTorchResidual


CONFIG = "configs/gypj_v16_cross_system_exploratory.json"
STATUS = "GYPJ_V16_CROSS_SYSTEM_LAYERWISE_EXPLORATORY_TRAINED"


def source_paths(root: Path, system: str) -> dict[str, Path]:
    source = Path(json.loads((root / CONFIG).read_text())["source_root"])
    return {"config": root / CONFIG,
            "dataset": source / "data_store/processed" / system / "dataset.npz",
            "geometry": source / "data_store/geometry" / system / "geometry.npz",
            "geometry_meta": source / "data_store/geometry" / system / "geometry.json",
            "model_code": root / "rebuttal/model.py",
            "runner": Path(__file__)}


def prepare(root: Path, manifest_path: Path) -> dict:
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    config = json.loads((root / CONFIG).read_text())
    source_hashes = {}
    for system in config["systems"]:
        for key, path in source_paths(root, system).items():
            source_hashes[f"{system}:{key}"] = sha(path)
    manifest = {"status": "GYPJ_V16_PRELOCKED_CROSS_SYSTEM_EXPLORATORY",
                "source_hashes": source_hashes, "systems": config["systems"],
                "seeds": config["seeds"], "test_used_for_selection": False,
                "geometry_gate_certified": False, "paper_faithful_result": False,
                "claim_boundary": config["claim_boundary"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(root: Path, manifest_path: Path, output: Path, system: str, seed: int, device: str) -> dict:
    config = json.loads((root / CONFIG).read_text()); manifest = json.loads(manifest_path.read_text())
    if system not in config["systems"] or seed not in config["seeds"]:
        raise ValueError("unregistered V16 setting")
    paths = source_paths(root, system)
    if any(manifest["source_hashes"][f"{system}:{key}"] != sha(path) for key, path in paths.items()):
        raise ValueError("V16 source hash changed")
    source = Path(config["source_root"]); activation = config["systems"][system]["activation"]
    output_dir = output / system / str(seed)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    with np.load(paths["dataset"], allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train_idx, val_idx, test_idx = data["train"].astype(int), data["val"].astype(int), data["test"].astype(int)
        q_mean, q_scale, z_mean, z_scale = data["q_mean"], data["q_scale"], data["z_mean"], data["z_scale"]
    with np.load(paths["geometry"], allow_pickle=False) as geometry:
        centers = geometry["centers"]
    row_map = {hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest(): i for i, row in enumerate(q)}
    center_indices = np.asarray([row_map.get(hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest(), -1) for row in centers], dtype=int)
    meta = json.loads(paths["geometry_meta"].read_text())
    rho, pi, projector = np.asarray(meta["rho"], float), np.asarray(meta["allocation"], float), np.asarray(meta["projector"], float)
    if np.any(center_indices < 0) or not np.array_equal(centers, q[center_indices]) or not np.isin(center_indices, train_idx).all():
        raise ValueError("V16 geometry centers are not train-only")
    x = ((q - q_mean) / q_scale).astype(np.float32); y = ((z - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed); np.random.seed(seed); torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.cuda.set_device(torch.device(device))
    model = PaperFaithfulGANR(x.shape[1], y.shape[1], projector, activation, adapter_scale=config["adapter_scale"]).float().to(device)
    if system == "nonlinear_heat_fem": physics = HeatFEMTorchResidual(z_mean, z_scale)
    else: physics = KuramotoTorchResidual(z_mean, z_scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    x_val, y_val = torch.as_tensor(x[val_idx], dtype=torch.float32, device=device), torch.as_tensor(y[val_idx], dtype=torch.float32, device=device)
    x_center = torch.as_tensor(((centers - q_mean) / q_scale).astype(np.float32), dtype=torch.float32, device=device)
    rho_gpu, pi_gpu = torch.as_tensor(rho, dtype=torch.float32, device=device), torch.as_tensor(pi, dtype=torch.float32, device=device)
    zmean_gpu, zscale_gpu = torch.as_tensor(z_mean, dtype=torch.float64, device=device), torch.as_tensor(z_scale, dtype=torch.float64, device=device)
    best, best_epoch, best_state = float("inf"), -1, None; started = time.perf_counter(); epochs = config["systems"][system]["epochs"]
    for epoch in range(epochs):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train_idx)); center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(center_indices)); model.train()
        for step, start in enumerate(range(0, len(order), config["batch_size"])):
            ids = train_idx[order[start:start + config["batch_size"]]]; xb = torch.as_tensor(x[ids], dtype=torch.float32, device=device); yb = torch.as_tensor(y[ids], dtype=torch.float32, device=device); qb = torch.as_tensor(q[ids], dtype=torch.float64, device=device)
            pos = (step * config["geometry_batch_size"]) % len(center_order); gids = np.resize(center_order[pos:pos + config["geometry_batch_size"]], config["geometry_batch_size"])
            optimizer.zero_grad(set_to_none=True); prediction, aux = model(xb, return_aux=True); mse = (prediction - yb).square().mean(); physical = prediction.to(torch.float64) * zscale_gpu + zmean_gpu; phys = physics(physical, qb).square().mean(); _, geo = model(x_center[gids], return_aux=True); rho_loss = (geo["rho"] - rho_gpu[gids]).square().mean(); pi_loss = .5 * (torch.sqrt(geo["pi"].clamp_min(0)) - torch.sqrt(pi_gpu[gids].clamp_min(0))).square().sum(-1).mean(); loss = mse + config["physics_weight"] * phys + config["rho_loss_weight"] * rho_loss + config["pi_loss_weight"] * pi_loss; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        model.eval();
        with torch.no_grad(): val_mse = float((model(x_val) - y_val).square().mean().cpu())
        if val_mse < best: best, best_epoch = val_mse, epoch; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]: break
    output_dir.mkdir(parents=True); checkpoint = output_dir / "checkpoint.pt"; torch.save({"state_dict": best_state, "seed": seed, "system": system, "status": STATUS}, checkpoint)
    metrics = {"status": STATUS, "system": system, "activation": activation, "seed": seed, "best_validation_mse": best, "best_epoch": best_epoch, "epochs_completed": epoch + 1, "training_wall_sec": time.perf_counter() - started, "train_count": len(train_idx), "validation_count": len(val_idx), "test_count": len(test_idx), "trainable_parameters": sum(p.numel() for p in model.parameters()), "test_used_for_selection": False, "paper_faithful_result": False, "geometry_gate_certified": False, "manifest_sha256": sha(manifest_path), "checkpoint_sha256": sha(checkpoint), "claim_boundary": manifest["claim_boundary"]}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n"); return metrics


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--prepare", action="store_true"); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--manifest", type=Path, required=True); parser.add_argument("--out", type=Path); parser.add_argument("--system", choices=("kuramoto64", "nonlinear_heat_fem")); parser.add_argument("--seed", type=int); parser.add_argument("--device", default="cuda:1"); args = parser.parse_args(); root = args.root.resolve()
    if args.prepare: print(json.dumps(prepare(root, args.manifest.resolve()), indent=2))
    else: print(json.dumps(train(root, args.manifest.resolve(), args.out.resolve(), args.system, args.seed, args.device), indent=2))


if __name__ == "__main__": main()
