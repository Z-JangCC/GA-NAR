"""Train revised rank-5/high-probe layer-wise candidates on train-only targets."""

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
from rebuttal.torch_ieee_residual import IEEE118TorchResidual


CONFIG = "configs/gypj_v14_revised_candidate_v1.json"
STATUS = "GYPJ_V14_REVISED_CANDIDATE_TRAINED_VALIDATION_SELECTED_HOLDOUT_UNREAD"


def prepare(root: Path, manifest_path: Path) -> dict:
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    config_path = root / CONFIG
    config = json.loads(config_path.read_text())
    gate_path = root / config["geometry_gate_summary"]
    targets_path = root / config["geometry_targets"]
    gate = json.loads(gate_path.read_text())
    if (config["seeds"] != [0, 1, 2] or config["adapter_scale"] != .01 or
            config["epochs"] != 200 or config["geometry_gate_certified"] or
            gate["status"] != "GYPJ_V14_REVISED_NUMERIC_GATE_PASS_NOT_SUBMITTED_APPENDIX_J" or
            not all(gate["numeric_pass"].values())):
        raise ValueError("V14 revised candidate protocol or gate changed")
    dataset_path = root / config["dataset"]
    manifest = {"status": "GYPJ_V14_PRELOCKED_REVISED_LAYERWISE_TRAINING",
                "protocol_id": config["protocol_id"], "seeds": config["seeds"],
                "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                                  "targets": sha(targets_path), "gate": sha(gate_path),
                                  "model_code": sha(root / "rebuttal/model.py"),
                                  "physics_code": sha(root / "rebuttal/torch_ieee_residual.py"),
                                  "runner": sha(Path(__file__))},
                "adapter_scale": config["adapter_scale"],
                "rho_loss_weight": config["rho_loss_weight"], "pi_loss_weight": config["pi_loss_weight"],
                "physics_weight": config["physical_residual_squared_weight"],
                "epochs": config["epochs"], "patience": config["early_stop_patience"],
                "batch_size": config["train_batch_size"], "geometry_batch_size": config["geometry_batch_size"],
                "learning_rate": config["learning_rate"], "weight_decay": config["weight_decay"],
                "checkpoint_selection": config["checkpoint_selection_metric"],
                "test_used_for_training_or_selection": False,
                "holdout_used_for_training_or_selection": False,
                "geometry_gate_certified": False,
                "claim_boundary": config["claim_boundary"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run(root: Path, manifest_path: Path, output: Path, seed: int, device: str) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if (seed not in manifest["seeds"] or manifest["source_hashes"]["runner"] != sha(Path(__file__)) or
            any(manifest["source_hashes"][key] != sha(path) for key, path in {
                "config": root / CONFIG,
                "dataset": root / "data_store/processed/ieee118_acpf_v2/dataset.npz",
                "targets": root / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz",
                "gate": root / "audits/gypj_v14_revised_gate_summary.json",
                "model_code": root / "rebuttal/model.py",
                "physics_code": root / "rebuttal/torch_ieee_residual.py"}.items())):
        raise ValueError("V14 manifest or source changed")
    folder = output / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    targets_path = root / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val = data["train"].astype(int), data["val"].astype(int)
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(targets_path, allow_pickle=False) as targets:
        center_indices = targets["center_indices"].astype(int)
        centers = targets["centers"]
        rho_target, pi_target, projector = targets["rho"], targets["pi"], targets["projector"]
    if not np.isin(center_indices, train).all() or not np.allclose(centers, q[center_indices], rtol=0, atol=1e-12):
        raise ValueError("V14 targets are not train-only or centers mismatch dataset")
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    x_center = x[center_indices]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(torch.device(device))
    model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=manifest["adapter_scale"]).float().to(device)
    physics = IEEE118TorchResidual(retained, removed, fixed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=manifest["learning_rate"], weight_decay=manifest["weight_decay"])
    x_val = torch.as_tensor(x[val], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(y[val], dtype=torch.float32, device=device)
    z_mean_gpu = torch.as_tensor(z_mean, dtype=torch.float64, device=device)
    z_scale_gpu = torch.as_tensor(z_scale, dtype=torch.float64, device=device)
    rho_gpu = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pi_gpu = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(manifest["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(center_indices))
        model.train()
        for step, start in enumerate(range(0, len(order), manifest["batch_size"])):
            ids = train[order[start:start + manifest["batch_size"]]]
            xb = torch.as_tensor(x[ids], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[ids], dtype=torch.float32, device=device)
            qb = torch.as_tensor(q[ids], dtype=torch.float64, device=device)
            gids = center_order[(step * manifest["geometry_batch_size"]) % len(center_order):
                                (step * manifest["geometry_batch_size"]) % len(center_order) + manifest["geometry_batch_size"]]
            if len(gids) < manifest["geometry_batch_size"]:
                gids = np.resize(gids, manifest["geometry_batch_size"])
            optimizer.zero_grad(set_to_none=True)
            prediction, aux = model(xb, return_aux=True)
            mse = (prediction - yb).square().mean()
            physical = prediction.to(torch.float64) * z_scale_gpu + z_mean_gpu
            physical_loss = physics(physical, qb).square().mean()
            _, geo_aux = model(torch.as_tensor(x_center[gids], dtype=torch.float32, device=device), return_aux=True)
            rho_loss = (geo_aux["rho"] - rho_gpu[gids]).square().mean()
            pi_loss = .5 * (torch.sqrt(geo_aux["pi"].clamp_min(0)) -
                            torch.sqrt(pi_gpu[gids].clamp_min(0))).square().sum(dim=-1).mean()
            loss = (mse + manifest["physics_weight"] * physical_loss +
                    manifest["rho_loss_weight"] * rho_loss + manifest["pi_loss_weight"] * pi_loss)
            if not torch.isfinite(loss):
                raise FloatingPointError("V14 loss is nonfinite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prediction = model(x_val)
            val_mse = float((val_prediction - y_val).square().mean().cpu())
        if val_mse < best_val:
            best_val, best_epoch = val_mse, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= manifest["patience"]:
            break
    if best_state is None:
        raise ValueError("V14 selected no checkpoint")
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "seed": seed, "status": STATUS}, checkpoint)
    metrics = {"status": STATUS, "seed": seed, "best_validation_mse": best_val,
               "best_epoch": best_epoch, "epochs_completed": epoch + 1,
               "training_wall_sec": time.perf_counter() - started,
               "train_count": len(train), "validation_count": len(val),
               "geometry_target_count": len(center_indices),
               "test_used_for_selection": False, "holdout_used_for_selection": False,
               "geometry_gate_certified": False, "paper_faithful_result": False,
               "manifest_sha256": sha(manifest_path), "dataset_sha256": sha(dataset_path),
               "targets_sha256": sha(targets_path), "checkpoint_sha256": sha(checkpoint),
               "claim_boundary": manifest["claim_boundary"]}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.root.resolve(), args.manifest.resolve()), indent=2))
    else:
        if args.out is None or args.seed is None:
            parser.error("--out and --seed required")
        print(json.dumps(run(args.root.resolve(), args.manifest.resolve(), args.out.resolve(), args.seed, args.device), indent=2))


if __name__ == "__main__":
    main()
