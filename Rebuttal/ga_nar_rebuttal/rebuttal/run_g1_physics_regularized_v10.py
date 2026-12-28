"""Train revised IEEE candidates with a differentiable physical residual penalty."""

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
from rebuttal.torch_ieee_residual import IEEE118TorchResidual


STATUS = "G1_REVISED_PHYSICS_REGULARIZED_TRAINED_HOLDOUT_UNEVALUATED"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, config_path: Path, output: Path,
        seed: int, device: str) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "G1_IEEE_REVISED_PHYSICS_REGULARIZED_V10" or
            config["system"] != "ieee118_acpf" or config["seeds"] != [0, 1, 2] or
            seed not in config["seeds"] or config["adapter_scale"] != .01 or
            config["rho_loss_weight"] != .01 or config["pi_loss_weight"] != .0001 or
            config["physical_residual_squared_weight"] != .05 or
            config["epochs"] != 200 or config["early_stop_patience"] != 50 or
            config["train_batch_size"] != 256 or
            config["auxiliary_center_batch_size"] != 64 or
            config["checkpoint_selection_metric"] != "original_validation_standardized_mse_only" or
            config["independent_holdout_used_for_training_or_selection"] or
            config["original_test_used_for_training_or_selection"] or
            config["paper_faithful_result_allowed"]):
        raise ValueError("V10 physics-regularized protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V10 physics-regularized training requires an explicit CUDA device")
    dataset_path = root / config["dataset"]
    target_path = root / config["geometry_targets"]
    target_verification_path = root / config["target_verification"]
    holdout_quality_path = root / config["independent_holdout_quality"]
    v9_verification_path = root / config["reference_v9_verification"]
    target_verification = json.loads(target_verification_path.read_text())
    holdout_quality = json.loads(holdout_quality_path.read_text())
    reference = json.loads(v9_verification_path.read_text())
    if (target_verification["status"] != "PASS_E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_NOT_CERTIFIED" or
            target_verification["source_hashes"]["geometry_targets"] != sha(target_path) or
            holdout_quality["status"] != "PASS_G1_IEEE_V10_INDEPENDENT_REAL_SOLVER_HOLDOUT_NOT_EVALUATED" or
            holdout_quality["model_evaluation_started"] or
            reference["status"] != "G1_REVISED_EXACT_TRACE_6_RUNS_MSE_RESIDUAL_VERIFIED_NOT_PAPER_CLAIM" or
            reference["paper_faithful_result"]):
        raise ValueError("V10 reference or untouched holdout is not verified")
    folder = output / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("V10 model run exists; verify before restarting")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        train, val = dataset["train"].astype(int), dataset["val"].astype(int)
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
        retained, removed = (dataset[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = dataset["fixed_output_values"]
    with np.load(target_path, allow_pickle=False) as targets:
        center_indices = targets["center_indices"].astype(int)
        centers, rho_target, pi_target, projector = (targets[key] for key in
                                                      ("centers", "rho", "pi", "projector"))
    if (not np.isin(center_indices, train).all() or
            np.intersect1d(center_indices, val).size or
            not np.array_equal(centers, q[center_indices])):
        raise ValueError("V10 train-only geometry targets have changed")
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(torch.device(device))
    model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01).float().to(device)
    physics = IEEE118TorchResidual(retained, removed, fixed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    x_val = torch.as_tensor(x[val], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(y[val], dtype=torch.float32, device=device)
    x_center = torch.as_tensor(x[center_indices], dtype=torch.float32, device=device)
    rho_center = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    z_mean_device = torch.as_tensor(z_mean, dtype=torch.float64, device=device)
    z_scale_device = torch.as_tensor(z_scale, dtype=torch.float64, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        train_order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(center_indices))
        model.train()
        for step, start in enumerate(range(0, len(train_order), config["train_batch_size"])):
            batch = train[train_order[start:start + config["train_batch_size"]]]
            xb = torch.as_tensor(x[batch], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[batch], dtype=torch.float32, device=device)
            q_physical = torch.as_tensor(q[batch], dtype=torch.float64, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            prediction_loss = (prediction - yb).square().mean()
            physical_state = prediction.to(torch.float64) * z_scale_device + z_mean_device
            physical_loss = physics(physical_state, q_physical).square().mean()
            center_batch = center_order[
                np.arange(step * config["auxiliary_center_batch_size"],
                          (step + 1) * config["auxiliary_center_batch_size"]) % len(center_order)]
            _, aux = model(x_center[center_batch], return_aux=True)
            rho_loss = (aux["rho"] - rho_center[center_batch]).square().mean()
            pi_loss = .5 * (
                torch.sqrt(aux["pi"].clamp_min(0)) -
                torch.sqrt(pi_center[center_batch].clamp_min(0))).square().sum(dim=-1).mean()
            loss = (prediction_loss + config["rho_loss_weight"] * rho_loss +
                    config["pi_loss_weight"] * pi_loss +
                    config["physical_residual_squared_weight"] * physical_loss)
            if not torch.isfinite(loss):
                raise ValueError("V10 training produced a nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(x_val) - y_val).square().mean().cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["early_stop_patience"]:
            break
    training_wall = time.perf_counter() - started
    if best_state is None:
        raise ValueError("V10 model selected no validation checkpoint")
    model.load_state_dict(best_state)
    model = model.double().eval()
    with torch.no_grad():
        val_prediction = model(x_val.to(torch.float64))
        val_physical = val_prediction * z_scale_device + z_mean_device
        val_residual = physics(val_physical, torch.as_tensor(q[val], dtype=torch.float64,
                                                           device=device))
        val_residual_mean = float(torch.linalg.vector_norm(val_residual, dim=1).mean().cpu() /
                                  math.sqrt(val_residual.shape[1]))
        _, aux = model(x_center.to(torch.float64), return_aux=True)
        rho_prediction, pi_prediction = aux["rho"].cpu().numpy(), aux["pi"].cpu().numpy()
    rho_target_mse = float(np.mean((rho_prediction - rho_target) ** 2))
    pi_target_hellinger = float(.5 * np.mean(np.sum(
        (np.sqrt(pi_prediction) - np.sqrt(pi_target)) ** 2, axis=1)))
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "seed": seed, "status": STATUS}, checkpoint)
    report = {"status": STATUS, "protocol_id": config["protocol_id"],
              "system": "ieee118_acpf", "seed": seed,
              "train_count": len(train), "validation_count": len(val),
              "geometry_target_count": len(center_indices),
              "adapter_scale": config["adapter_scale"],
              "rho_loss_weight": config["rho_loss_weight"],
              "pi_loss_weight": config["pi_loss_weight"],
              "physical_residual_squared_weight": config["physical_residual_squared_weight"],
              "best_epoch": best_epoch, "best_val_mse": best_val,
              "validation_physical_residual_mean": val_residual_mean,
              "train_center_rho_target_mse": rho_target_mse,
              "train_center_pi_target_hellinger": pi_target_hellinger,
              "training_wall_sec": training_wall,
              "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
              "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()
                                          if parameter.requires_grad),
              "device": device, "tf32_allowed": False,
              "original_test_evaluated": False,
              "independent_holdout_evaluated": False,
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "geometry_targets_certified": False,
              "geometry_gate_status": "NOT_CERTIFIED",
              "source_hashes": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "geometry_targets": sha(target_path),
                                "target_verification": sha(target_verification_path),
                                "holdout_quality": sha(holdout_quality_path),
                                "reference_v9": sha(v9_verification_path),
                                "checkpoint": sha(checkpoint),
                                "torch_physics_code": sha(root / "rebuttal/torch_ieee_residual.py"),
                                "code": sha(Path(__file__))},
              "scope": "Same revised rank-5 projector and train-only rho/pi loss as V9, plus fixed differentiable IEEE residual penalty on original training examples. Original validation MSE alone selects checkpoint. No original test or independent holdout predictions are generated here."}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out, args.seed, args.device)
    print(json.dumps({key: report[key] for key in
                      ("status", "seed", "best_val_mse",
                       "validation_physical_residual_mean",
                       "independent_holdout_evaluated")}, indent=2))


if __name__ == "__main__":
    main()
