"""Two-stage matched P/R/U controls with realized exact-uniform allocation."""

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


def hellinger(pi: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return .5 * (pi.clamp_min(0).sqrt() - target.clamp_min(0).sqrt()).square().sum(-1).mean()


def descriptor_heads(model: CalibratedGANR, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    projector = model.projector.to(dtype=x.dtype, device=x.device)
    dominant_input = x @ projector.T
    dominant = model.dominant_encoder(dominant_input)
    complement = model.complement_encoder(x - dominant_input)
    shared = model.controller(torch.cat((x, dominant, complement), dim=-1))
    return (torch.sigmoid(model.rho_head(shared)).squeeze(-1),
            torch.softmax(model.pi_head(shared), dim=-1))


def train(workspace: Path, root: Path, config_path: Path, output: Path,
          system: str, activation: str, variant: str, seed: int,
          device: str) -> dict:
    config = json.loads(config_path.read_text())
    source_path = root / config["source_training_data_protocol"]
    source = json.loads(source_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_TWO_STAGE_FAIR_PROJECTOR_ALLOCATION_CONTROLS_V91" or
            config["status"] != "FROZEN_BEFORE_V91_TRAINING_AND_V92_TEST_LABELS" or
            config["variants"] != ["physics_true", "projector_random",
                                   "allocation_uniform_exact"] or
            config["seeds"] != [0, 1, 2] or
            config["rank_by_system"] != {"ieee118_acpf": 4,
                                         "kuramoto64": 1,
                                         "nonlinear_heat_fem": 3} or
            config["response_scale"] != .02 or
            config["stage_a"]["epochs"] != 200 or
            config["stage_b"]["epochs"] != 400 or
            config["stage_b"]["allocation_temperature"] != 1.0 or
            not config["same_total_architecture_and_stage_b_trainable_capacity_all_arms"] or
            not config["train_centers_only_for_geometry"] or
            not config["new_holdout_after_all_checkpoints_freeze"] or
            config["test_or_holdout_used_for_training_or_selection"] or
            activation not in config["systems"].get(system, ()) or
            variant not in config["variants"] or seed not in config["seeds"] or
            not device.startswith("cuda:") or not torch.cuda.is_available()):
        raise ValueError("V91 frozen matched-control protocol invalid")
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    dataset_path, target_path, target_audit_path = source_paths(workspace, root, source, system)
    target_audit = json.loads(target_audit_path.read_text())
    if (target_audit["source_hashes"]["targets"] != sha(target_path) or
            target_audit["rank"] != config["rank_by_system"][system]):
        raise ValueError("V91 source target bank invalid")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train_ids, val_ids, test_ids = (data[key].astype(int) for key in
                                        ("train", "val", "test"))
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
    if (not np.array_equal(q[indices], centers) or
            not np.isin(indices, train_ids).all() or
            np.intersect1d(indices, val_ids).size or
            np.intersect1d(indices, test_ids).size or
            pi_bank.shape != (4, len(indices), 2)):
        raise ValueError("V91 geometry target leakage or shape invalid")
    projector_index = seed + 1 if variant == "projector_random" else 0
    projector = projectors[projector_index]
    if (not np.allclose(projector @ projector, projector, atol=1e-10, rtol=0) or
            abs(float(np.trace(projector)) - config["rank_by_system"][system]) > 1e-8):
        raise ValueError("V91 rank-matched projector invalid")
    pi_target = (np.full((len(indices), 2), .5)
                 if variant == "allocation_uniform_exact" else pi_bank[projector_index])
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = CalibratedGANR(q.shape[1], z.shape[1], projector, activation,
                           adapter_scale=config["stage_b"]["adapter_scale"],
                           allocation_temperature=1.0).to(device)
    with torch.no_grad():
        model.pi_head.weight.zero_()
        model.pi_head.bias.zero_()
        model.log_allocation_temperature.zero_()
    model.log_allocation_temperature.requires_grad_(False)
    geometry_indices = np.random.default_rng(
        config["geometry_split_seed"] + seed).permutation(len(indices))
    geometry_train_count = int(config["geometry_center_train_fraction"] * len(indices))
    geometry_train = geometry_indices[:geometry_train_count]
    geometry_val = geometry_indices[geometry_train_count:]
    if len(geometry_val) < 1:
        raise ValueError("V91 geometry validation split empty")
    xc = torch.as_tensor(x[indices], device=device)
    rt = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pt = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    descriptor_modules = (model.dominant_encoder, model.complement_encoder,
                          model.controller, model.rho_head, model.pi_head)
    descriptor_params = [parameter for module in descriptor_modules
                         for parameter in module.parameters()]
    stage_a = config["stage_a"]
    optimizer_a = torch.optim.AdamW(descriptor_params, lr=stage_a["learning_rate"],
                                    weight_decay=stage_a["weight_decay"])
    best_a, best_a_epoch, best_a_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(stage_a["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(geometry_train)
        model.train()
        for start in range(0, len(order), stage_a["batch_size"]):
            batch = order[start:start + stage_a["batch_size"]]
            optimizer_a.zero_grad(set_to_none=True)
            rho_hat, pi_hat = descriptor_heads(model, xc[batch])
            rho_loss = (rho_hat - rt[batch]).square().mean()
            pi_loss = hellinger(pi_hat, pt[batch])
            loss = rho_loss + pi_loss
            if not torch.isfinite(loss):
                raise ValueError("V91 nonfinite descriptor loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(descriptor_params,
                                           stage_a["gradient_clip_norm"])
            optimizer_a.step()
        model.eval()
        with torch.no_grad():
            rho_hat, pi_hat = descriptor_heads(model, xc[geometry_val])
            score = float(((rho_hat - rt[geometry_val]).square().mean() +
                           hellinger(pi_hat, pt[geometry_val])).cpu())
        if score < best_a:
            best_a, best_a_epoch = score, epoch
            best_a_state = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
    if best_a_state is None:
        raise ValueError("V91 descriptor stage selected no checkpoint")
    model.load_state_dict(best_a_state)
    model.eval()
    with torch.no_grad():
        rho_hat, pi_hat = descriptor_heads(model, xc[geometry_val])
        rho_val_rmse = float((rho_hat - rt[geometry_val]).square().mean().sqrt().cpu())
        pi_val_rmse = float((pi_hat - pt[geometry_val]).square().mean().sqrt().cpu())
        uniform_max_deviation = float((pi_hat - .5).abs().max().cpu())
    if (variant == "allocation_uniform_exact" and
            uniform_max_deviation > config["uniform_realized_allocation_tolerance"]):
        raise ValueError("V91 uniform head is not exactly uniform after stage A")
    for module in descriptor_modules:
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    stage_b = config["stage_b"]
    optimizer_b = torch.optim.AdamW(trainable, lr=stage_b["learning_rate"],
                                    weight_decay=stage_b["weight_decay"])
    xt = torch.as_tensor(x[train_ids], device=device)
    yt = torch.as_tensor(y[train_ids], device=device)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    best_b, best_b_epoch, best_b_state = float("inf"), -1, None
    for epoch in range(stage_b["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train_ids))
        model.train()
        for start in range(0, len(order), stage_b["batch_size"]):
            batch = order[start:start + stage_b["batch_size"]]
            optimizer_b.zero_grad(set_to_none=True)
            prediction = model(xt[batch])
            loss = (prediction - yt[batch]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("V91 nonfinite prediction loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, stage_b["gradient_clip_norm"])
            optimizer_b.step()
        model.eval()
        with torch.no_grad():
            mse = float((model(xv) - yv).square().mean().cpu())
        if mse < best_b:
            best_b, best_b_epoch = mse, epoch
            best_b_state = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
    if best_b_state is None:
        raise ValueError("V91 prediction stage selected no checkpoint")
    model.load_state_dict(best_b_state)
    model = model.double().eval().cpu()
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.from_numpy(x[val_ids[start:start + 256]]).double()).numpy()
            for start in range(0, len(val_ids), 256)])
        _, aux = model(torch.from_numpy(x[val_ids[:min(256, len(val_ids))]]).double(),
                       return_aux=True)
    if abs(float(np.mean((prediction - y[val_ids])**2)) - best_b) > 5e-8:
        raise ValueError("V91 validation checkpoint replay failed")
    effective_pi = torch.softmax(
        aux["pi"].clamp_min(1e-12).log() / model.allocation_temperature,
        dim=-1).numpy()
    uniform_effective_max = float(np.max(np.abs(effective_pi - .5)))
    if (variant == "allocation_uniform_exact" and
            uniform_effective_max > config["uniform_realized_allocation_tolerance"]):
        raise ValueError("V91 uniform allocation drifted during stage B")
    physical = prediction * z_scale + z_mean
    if system == "ieee118_acpf":
        full = np.empty((len(val_ids), full_dim))
        full[:, retained] = physical
        full[:, removed] = fixed
        physical = full
    physics = make_system(system)
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(physical, q[val_ids])])
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_b_state, "system": system,
                "activation": activation, "variant": variant, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint_path)
    report = {"status": "LRKZ_V91_TWO_STAGE_FAIR_CONTROL_CHECKPOINT",
              "system": system, "activation": activation,
              "variant": variant, "seed": seed,
              "descriptor_stage_epochs_completed": stage_a["epochs"],
              "descriptor_best_epoch": best_a_epoch,
              "descriptor_val_loss": best_a,
              "descriptor_val_rho_rmse": rho_val_rmse,
              "descriptor_val_pi_rmse": pi_val_rmse,
              "descriptor_val_uniform_max_abs_deviation": uniform_max_deviation,
              "prediction_stage_epochs_completed": stage_b["epochs"],
              "prediction_best_epoch": best_b_epoch,
              "validation_mse": best_b,
              "validation_residual": float(residual.mean()),
              "uniform_effective_pi_max_abs_deviation": uniform_effective_max,
              "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
              "stage_b_trainable_parameters": sum(parameter.numel() for parameter in trainable),
              "training_wall_sec": time.perf_counter() - started,
              "test_or_holdout_used_for_training_or_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "source_protocol": sha(source_path),
                                "dataset": sha(dataset_path),
                                "targets": sha(target_path),
                                "target_verification": sha(target_audit_path),
                                "model_v68": sha(root / "rebuttal/model_v68.py"),
                                "model_v69": sha(root / "rebuttal/model_v69.py"),
                                "training_code": sha(Path(__file__)),
                                "checkpoint": sha(checkpoint_path)}}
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
    result = train(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve(),
                   args.system, args.activation, args.variant,
                   args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "seed",
                       "descriptor_val_pi_rmse", "validation_mse",
                       "validation_residual", "uniform_effective_pi_max_abs_deviation")},
                     indent=2))


if __name__ == "__main__":
    main()
