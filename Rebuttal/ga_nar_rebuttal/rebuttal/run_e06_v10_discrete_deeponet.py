"""Validation-led fixed-node DeepONet follow-up on the locked IEEE V10 data."""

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

from rebuttal.run_e06_deeponet_h7 import sha
from rebuttal.torch_ieee_residual import IEEE118TorchResidual


STATUS = "E06_V10_DISCRETE_DEEPONET_TRAINED_HOLDOUT_UNEVALUATED"


class DiscreteDeepONet(nn.Module):
    def __init__(self, width: int, rank: int):
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(99, width), nn.GELU(),
                                    nn.Linear(width, width), nn.GELU(),
                                    nn.Linear(width, rank))
        self.trunk = nn.Parameter(torch.randn(180, rank) / math.sqrt(rank))
        self.input_skip = nn.Linear(99, 180)
        nn.init.normal_(self.branch[-1].weight, std=0.01)
        nn.init.zeros_(self.branch[-1].bias)
        nn.init.normal_(self.input_skip.weight, std=0.01)
        nn.init.zeros_(self.input_skip.bias)
        self.rank = rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.branch(x) @ self.trunk.T) / math.sqrt(self.rank) + self.input_skip(x)


def choose_architecture(target: int) -> dict:
    options = []
    for rank in (64, 96, 128, 160, 192):
        for width in range(128, 513):
            count = (width * width + (99 + rank + 2) * width +
                     rank * 181 + 99 * 180 + 180)
            options.append((abs(count - target), rank, width, count))
    gap, rank, width, count = min(options)
    actual = sum(p.numel() for p in DiscreteDeepONet(width, rank).parameters())
    if actual != count or gap / target > .005:
        raise ValueError("Discrete DeepONet capacity cannot be matched")
    return {"width": width, "rank": rank, "trainable_parameters": count,
            "reference_trainable_parameters": target, "relative_parameter_gap": gap / target}


def source_paths(root: Path, config: dict) -> dict[str, Path]:
    return {"v10_config": root / "configs/g1_physics_regularized_v10.json",
            "dataset": root / config["dataset"],
            "holdout_labels": root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz",
            "holdout_quality": root / config["independent_holdout_quality"],
            "v10_reference_audit": root / "audits/g1_holdout_v10_verification.json",
            "physics_code": root / "rebuttal/torch_ieee_residual.py",
            "continuous_v1_manifest": root / "configs/e06_v10_deeponet_locked_v1.json"}


def prepare(root: Path, manifest_path: Path) -> dict:
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    config = json.loads((root / "configs/g1_physics_regularized_v10.json").read_text())
    first = json.loads((root / "configs/e06_v10_deeponet_locked_v1.json").read_text())
    if (config["seeds"] != [0, 1, 2] or first["seeds"] != [0, 1, 2] or
            first["independent_holdout_used_for_training_or_selection"] is not False):
        raise ValueError("V10 validation-only reference is incomplete")
    architecture = choose_architecture(341019)
    paths = source_paths(root, config)
    manifest = {"status": "LOCKED_E06_V10_DISCRETE_DEEPONET_VALIDATION_FOLLOWUP",
                "source_root": str(root), "code_sha256": sha(Path(__file__)),
                "source_hashes": {key: sha(path) for key, path in paths.items()},
                "reason": "Continuous output-index trunk had poor original-validation MSE before independent-holdout evaluation; fixed-node trainable trunk is a prespecified follow-up based only on validation.",
                "architecture": architecture, "seeds": [0, 1, 2],
                "epochs": config["epochs"], "patience": config["early_stop_patience"],
                "batch_size": config["train_batch_size"], "learning_rate": config["learning_rate"],
                "weight_decay": config["weight_decay"],
                "gradient_clip_norm": config["gradient_clip_norm"],
                "physics_residual_squared_weight": config["physical_residual_squared_weight"],
                "checkpoint_selection": config["checkpoint_selection_metric"],
                "rho_pi_targets_supplied": False,
                "independent_holdout_used_for_training_or_selection": False,
                "original_test_used_for_training_or_selection": False,
                "claim_boundary": "Revised IEEE candidate alone receives train-only rho/pi targets; geometry gate remains uncertified. Fixed-node trunk applies only to this fixed output discretization."}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run(manifest_path: Path, output: Path, seed: int, device: str) -> dict:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("E06 V10 requires deterministic CuBLAS workspace")
    manifest = json.loads(manifest_path.read_text())
    if seed not in manifest["seeds"] or manifest["code_sha256"] != sha(Path(__file__)):
        raise ValueError("E06 V10 discrete-trunk manifest or code changed")
    root = Path(manifest["source_root"])
    config = json.loads((root / "configs/g1_physics_regularized_v10.json").read_text())
    paths = source_paths(root, config)
    if any(sha(path) != manifest["source_hashes"][key] for key, path in paths.items()):
        raise ValueError("E06 V10 discrete-trunk source changed")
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
    arch = manifest["architecture"]
    model = DiscreteDeepONet(arch["width"], arch["rank"]).float().to(device)
    if sum(p.numel() for p in model.parameters()) != arch["trainable_parameters"]:
        raise ValueError("Discrete DeepONet parameter count differs")
    physics = IEEE118TorchResidual(retained, removed, fixed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=manifest["learning_rate"],
                                  weight_decay=manifest["weight_decay"])
    x_val = torch.as_tensor(x[val], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(y[val], dtype=torch.float32, device=device)
    z_mean_gpu = torch.as_tensor(z_mean, dtype=torch.float64, device=device)
    z_scale_gpu = torch.as_tensor(z_scale, dtype=torch.float64, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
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
                raise FloatingPointError("Discrete DeepONet loss is nonfinite")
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
        raise ValueError("No selected discrete DeepONet checkpoint")
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "seed": seed, "status": STATUS}, checkpoint)
    metrics = {"status": STATUS, "seed": seed, "architecture": arch,
               "best_validation_mse": best_val, "best_epoch": best_epoch,
               "epochs_completed": epoch + 1,
               "training_wall_sec": time.perf_counter() - started,
               "train_count": len(train), "validation_count": len(val),
               "independent_holdout_evaluated": False, "original_test_evaluated": False,
               "test_used_for_selection": False, "paper_faithful_result": False,
               "geometry_gate_certified": False,
               "manifest_sha256": sha(manifest_path),
               "dataset_sha256": sha(paths["dataset"]),
               "checkpoint_sha256": sha(checkpoint),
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
