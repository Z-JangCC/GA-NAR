"""Matched stronger-pi fine-tuning of frozen V70 P/R/U checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, variant: str, seed: int,
        device: str) -> dict:
    config = json.loads(config_path.read_text())
    train_path = root / config["source_training_protocol"]
    source_train = json.loads(train_path.read_text())
    source = json.loads((root / source_train["source_protocol"]).read_text())
    audit_path = root / config["source_training_verification"]
    audit = json.loads(audit_path.read_text())
    if (config["protocol_id"] != "LRKZ_EQUAL_ARM_PI_FIDELITY_FINETUNE_PILOT_V73" or
            config["status"] != "FROZEN_BEFORE_V73_TRAINING" or
            audit["status"] != "PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS" or
            audit["models"] != 63 or audit["source_hashes"]["config"] != sha(train_path) or
            not config["development_only"] or not config["train_centers_only"] or
            not config["same_architecture_capacity_and_budget_all_arms"] or
            config["test_or_holdout_used"] or
            config["epochs"] != 100 or config["pi_loss_weight"] != .01 or
            activation not in config["systems"].get(system, ()) or
            variant not in config["variants"] or seed not in config["seeds"] or
            not device.startswith("cuda:") or not torch.cuda.is_available()):
        raise ValueError("V73 frozen development protocol invalid")
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    source_folder = (root / config["source_training_root"] / system /
                     activation / variant / str(seed))
    source_metric = json.loads((source_folder / "metrics.json").read_text())
    source_checkpoint = source_folder / "checkpoint.pt"
    if source_metric["source_hashes"]["checkpoint"] != sha(source_checkpoint):
        raise ValueError("V73 source checkpoint changed")
    dataset_path, target_path, _ = source_paths(workspace, root, source, system)
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        if system == "ieee118_acpf":
            retained = data["retained_output_indices"].astype(int)
            removed = data["removed_output_indices"].astype(int)
            fixed = data["fixed_output_values"]
            full_dim = int(data["original_output_dimension"])
    with np.load(target_path, allow_pickle=False) as bank:
        indices, centers, rho_target, pi_bank, projectors = (bank[key] for key in
            ("center_indices", "centers", "rho", "pi", "projectors"))
    if (not np.array_equal(q[indices], centers) or not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size):
        raise ValueError("V73 train-center leakage")
    projector_index = seed + 1 if variant == "projector_random" else 0
    pi_target = (np.full((len(indices), 2), .5) if variant == "allocation_uniform"
                 else pi_bank[projector_index])
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed + 730000)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = CalibratedGANR(
        q.shape[1], z.shape[1], projectors[projector_index], activation,
        adapter_scale=source_train["adapter_scale"],
        allocation_temperature=source_train["initial_temperature_by_system"][system])
    state = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    x_train, y_train = (torch.as_tensor(array, device=device) for array in (x[train], y[train]))
    x_val, y_val = (torch.as_tensor(array, device=device) for array in (x[val], y[val]))
    x_center = torch.as_tensor(x[indices], device=device)
    rho_center = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_mse, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng((seed + 73) * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng((seed + 73) * 1000003 + epoch + 700001).permutation(len(indices))
        model.train()
        for step, start in enumerate(range(0, len(order), config["batch_size"])):
            batch = order[start:start + config["batch_size"]]
            center_batch = center_order[
                np.arange(step * config["auxiliary_center_batch_size"],
                          (step + 1) * config["auxiliary_center_batch_size"]) % len(indices)]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x_train[batch])
            _, aux = model(x_center[center_batch], return_aux=True)
            mse = (prediction - y_train[batch]).square().mean()
            rho_loss = (aux["rho"] - rho_center[center_batch]).square().mean()
            pi_loss = .5 * (aux["pi"].clamp_min(0).sqrt() -
                            pi_center[center_batch].clamp_min(0).sqrt()).square().sum(-1).mean()
            loss = (mse + config["rho_loss_weight"] * rho_loss +
                    config["pi_loss_weight"] * pi_loss)
            if not torch.isfinite(loss):
                raise ValueError("V73 nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = float((model(x_val) - y_val).square().mean().cpu())
        if epoch >= 50 and val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("V73 no eligible validation checkpoint")
    model.load_state_dict(best_state)
    model = model.double().eval().cpu()
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.from_numpy(x[val[start:start + 256]]).double()).numpy()
            for start in range(0, len(val), 256)])
        pi_prediction, effective_pi = [], []
        for start in range(0, len(indices), 128):
            _, aux = model(torch.from_numpy(x[indices[start:start + 128]]).double(),
                           return_aux=True, return_diagnostics=True)
            pi_prediction.append(aux["pi"].numpy())
            effective_pi.append(model.last_diagnostics[0]["effective_pi"].numpy())
    pi_prediction = np.concatenate(pi_prediction)
    effective_pi = np.concatenate(effective_pi)
    physical = prediction * z_scale + z_mean
    if system == "ieee118_acpf":
        full = np.empty((len(val), full_dim))
        full[:, retained] = physical
        full[:, removed] = fixed
        physical = full
    physics = make_system(system)
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(physical, q[val])])
    if abs(best_mse - float(np.mean((prediction - y[val]) ** 2))) > 5e-8:
        raise ValueError("V73 validation checkpoint replay failed")
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "variant": variant,
                "seed": seed, "protocol_id": config["protocol_id"]}, checkpoint)
    report = {"status": "LRKZ_V73_EQUAL_ARM_PI_FIDELITY_DEVELOPMENT",
              "system": system, "activation": activation, "variant": variant,
              "seed": seed, "best_epoch": best_epoch,
              "validation_mse": best_mse, "validation_residual": float(residual.mean()),
              "pi_target_rmse": float(np.sqrt(np.mean((pi_prediction - pi_target) ** 2))),
              "effective_pi_sd": float(effective_pi[:, 0].std(ddof=1)),
              "learned_temperature": float(model.log_allocation_temperature.exp().detach()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "epochs_completed": config["epochs"], "training_wall_sec": time.perf_counter() - started,
              "test_or_holdout_used": False,
              "source_hashes": {"config": sha(config_path), "source_checkpoint": sha(source_checkpoint),
                                "dataset": sha(dataset_path), "targets": sha(target_path),
                                "model_v68": sha(root / "rebuttal/model_v68.py"),
                                "model_v69": sha(root / "rebuttal/model_v69.py"),
                                "runner": sha(Path(__file__)), "checkpoint": sha(checkpoint)}}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("system", "activation", "variant"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                 args.out.resolve(), args.system, args.activation,
                 args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "validation_mse",
                       "validation_residual", "effective_pi_sd")}, indent=2))


if __name__ == "__main__":
    main()
