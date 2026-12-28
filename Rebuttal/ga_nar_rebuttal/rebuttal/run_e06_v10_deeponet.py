"""Validation-locked DeepONet comparator for the revised IEEE V10 candidate."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rebuttal.run_e06_deeponet_h7 import PairedDeepONet, select_architecture, sha
from rebuttal.torch_ieee_residual import IEEE118TorchResidual


STATUS = "E06_V10_IEEE_DEEPONET_TRAINED_HOLDOUT_UNEVALUATED"


class ZeroAnchor(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros((len(x), self.output_dim))


def make_model(seed: int, architecture: dict) -> PairedDeepONet:
    torch.manual_seed(seed)
    model = PairedDeepONet(99, 180, "relu", architecture["width"], architecture["rank"])
    model.anchor = ZeroAnchor(180)
    nn.init.normal_(model.branch[-1].weight, std=0.01)
    nn.init.zeros_(model.branch[-1].bias)
    nn.init.normal_(model.input_skip.weight, std=0.01)
    nn.init.zeros_(model.input_skip.bias)
    return model


def prepare(root: Path, manifest_path: Path) -> dict:
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    config_path = root / "configs/g1_physics_regularized_v10.json"
    config = json.loads(config_path.read_text())
    if (config["seeds"] != [0, 1, 2] or config["epochs"] != 200 or
            config["checkpoint_selection_metric"] != "original_validation_standardized_mse_only"):
        raise ValueError("Reference V10 protocol changed")
    candidate = root / "audits/g1_holdout_v10_verification.json"
    reference = json.loads(candidate.read_text())
    if (reference["status"] != "PASS_G1_IEEE_V10_NEW_HOLDOUT_MSE_RESIDUAL_REPLAYED_EXPLORATORY" or
            reference["paper_faithful_result"]):
        raise ValueError("V10 reference is not replay-verified")
    target = 341019
    architecture = select_architecture(99, 180, "relu", target)
    paths = {
        "v10_config": config_path,
        "dataset": root / config["dataset"],
        "holdout_labels": root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz",
        "holdout_quality": root / config["independent_holdout_quality"],
        "v10_reference_audit": candidate,
        "v10_physics_code": root / "rebuttal/torch_ieee_residual.py",
        "deeponet_model_code": root / "rebuttal/run_e06_deeponet_h7.py",
    }
    manifest = {"status": "LOCKED_E06_V10_IEEE_EXPLORATORY_NOT_FINAL_GANAR",
                "source_root": str(root), "code_sha256": sha(Path(__file__)),
                "source_hashes": {key: sha(path) for key, path in paths.items()},
                "architecture": architecture, "seeds": [0, 1, 2],
                "epochs": config["epochs"], "patience": config["early_stop_patience"],
                "batch_size": config["train_batch_size"],
                "learning_rate": config["learning_rate"],
                "weight_decay": config["weight_decay"],
                "gradient_clip_norm": config["gradient_clip_norm"],
                "physics_residual_squared_weight": config["physical_residual_squared_weight"],
                "checkpoint_selection": config["checkpoint_selection_metric"],
                "input_representation": "standardized IEEE q and fixed output index coordinates",
                "geometry_rho_pi_supervision": False,
                "independent_holdout_used_for_training_or_selection": False,
                "original_test_used_for_training_or_selection": False,
                "scope": "Capacity-matched operator baseline with the same V10 differentiable physics penalty and train/validation protocol; V10 candidate alone also receives train-only rho/pi geometry targets. Geometry gate is not certified."}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run(manifest_path: Path, output: Path, seed: int, device: str) -> dict:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("E06 V10 DeepONet requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    manifest = json.loads(manifest_path.read_text())
    if seed not in manifest["seeds"] or manifest["code_sha256"] != sha(Path(__file__)):
        raise ValueError("E06 V10 seed or code is not locked")
    root = Path(manifest["source_root"])
    config = json.loads((root / "configs/g1_physics_regularized_v10.json").read_text())
    paths = {
        "v10_config": root / "configs/g1_physics_regularized_v10.json",
        "dataset": root / config["dataset"],
        "holdout_labels": root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz",
        "holdout_quality": root / config["independent_holdout_quality"],
        "v10_reference_audit": root / "audits/g1_holdout_v10_verification.json",
        "v10_physics_code": root / "rebuttal/torch_ieee_residual.py",
        "deeponet_model_code": root / "rebuttal/run_e06_deeponet_h7.py",
    }
    if any(sha(path) != manifest["source_hashes"][key] for key, path in paths.items()):
        raise ValueError("E06 V10 locked source changed")
    folder = output / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    with np.load(paths["dataset"], allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val = data["train"].astype(int), data["val"].astype(int)
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(torch.device(device))
    model = make_model(seed, manifest["architecture"]).float().to(device)
    physics = IEEE118TorchResidual(retained, removed, fixed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=manifest["learning_rate"],
                                  weight_decay=manifest["weight_decay"])
    x_val = torch.as_tensor(x[val], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(y[val], dtype=torch.float32, device=device)
    z_mean_gpu = torch.as_tensor(z_mean, dtype=torch.float64, device=device)
    z_scale_gpu = torch.as_tensor(z_scale, dtype=torch.float64, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    start_time = time.perf_counter()
    for epoch in range(manifest["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        model.train()
        for start in range(0, len(order), manifest["batch_size"]):
            indices = train[order[start:start + manifest["batch_size"]]]
            xb = torch.as_tensor(x[indices], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[indices], dtype=torch.float32, device=device)
            qb = torch.as_tensor(q[indices], dtype=torch.float64, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            mse = (prediction - yb).square().mean()
            physical = prediction.to(torch.float64) * z_scale_gpu + z_mean_gpu
            residual_loss = physics(physical, qb).square().mean()
            loss = mse + manifest["physics_residual_squared_weight"] * residual_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("E06 V10 DeepONet loss is nonfinite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), manifest["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = float((model(x_val) - y_val).square().mean().cpu())
        if val_mse < best_val:
            best_val, best_epoch = val_mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= manifest["patience"]:
            break
    if best_state is None:
        raise ValueError("No validation-selected DeepONet checkpoint")
    wall = time.perf_counter() - start_time
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "seed": seed, "status": STATUS}, checkpoint)
    metrics = {"status": STATUS, "seed": seed,
               "architecture": manifest["architecture"],
               "best_validation_mse": best_val, "best_epoch": best_epoch,
               "epochs_completed": epoch + 1, "training_wall_sec": wall,
               "train_count": len(train), "validation_count": len(val),
               "independent_holdout_evaluated": False,
               "original_test_evaluated": False,
               "paper_faithful_result": False, "geometry_gate_certified": False,
               "test_used_for_selection": False,
               "manifest_sha256": sha(manifest_path),
               "dataset_sha256": sha(paths["dataset"]),
               "checkpoint_sha256": sha(checkpoint),
               "claim_boundary": manifest["scope"]}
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
        report = prepare(args.root.resolve(), args.manifest.resolve())
        print(json.dumps({"status": report["status"],
                          "architecture": report["architecture"]}, indent=2))
    else:
        if args.out is None or args.seed is None:
            parser.error("--out and --seed are required to train")
        print(json.dumps(run(args.manifest.resolve(), args.out.resolve(),
                             args.seed, args.device), indent=2))


if __name__ == "__main__":
    main()
