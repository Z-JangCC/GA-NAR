"""Missing fourth factorial arm: random projector with exact-uniform allocation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.train_lrkz_fair_controls_v91 import descriptor_heads


def train(workspace: Path, root: Path, config_path: Path, output: Path,
          system: str, activation: str, variant: str, seed: int,
          device: str) -> dict:
    config = json.loads(config_path.read_text())
    reference_path = root / config["source_training_protocol"]
    reference = json.loads(reference_path.read_text())
    source_path = root / reference["source_training_data_protocol"]
    source = json.loads(source_path.read_text())
    target_root = root / reference["target_root"]
    target_path = target_root / system / "targets.npz"
    target_summary_path = target_root / system / "summary.json"
    gate_path = root / config["source_target_verification"]
    gate = json.loads(gate_path.read_text())
    reference_audit_path = root / config["source_v99_training_verification"]
    reference_audit = json.loads(reference_audit_path.read_text())
    target_summary = json.loads(target_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_RANDOM_PROJECTOR_EXACT_UNIFORM_FACTORIAL_V106" or
            config["status"] != "LOCKED_BEFORE_V106_TRAINING_AND_V107_HOLDOUT" or
            config["variant"] != "random_uniform_exact" or
            config["reference_variants"] != reference["variants"] or
            variant != "random_uniform_exact" or
            config["systems"] != reference["systems"] or
            config["rank_by_system"] != reference["rank_by_system"] or
            config["geometry_center_train_fraction"] !=
                reference["geometry_center_train_fraction"] or
            config["geometry_split_seed"] != reference["geometry_split_seed"] or
            any(config[stage][key] != reference[stage][key]
                for stage in ("stage_a", "stage_b")
                for key in ("epochs", "batch_size", "learning_rate",
                            "weight_decay", "gradient_clip_norm")) or
            config["stage_b"]["adapter_scale"] !=
                reference["stage_b"]["adapter_scale"] or
            reference_audit["status"] !=
                "PASS_LRKZ_V99_63_EXACT_TRACE_MATCHED_CHECKPOINTS" or
            reference_audit["models"] != 63 or
            reference_audit["source_hashes"]["config"] != sha(reference_path) or
            config["seeds"] != [0, 1, 2] or
            config["stage_a"]["epochs"] != 300 or
            config["stage_b"]["epochs"] != 400 or
            config["stage_b"]["allocation_temperature"] != 1.0 or
            not config["train_centers_only_for_geometry"] or
            not config["same_total_and_stage_b_trainable_parameters_as_v99_within_setting"] or
            not config["new_holdout_after_all_checkpoints_freeze"] or
            config["test_or_holdout_used_for_training_or_selection"] or
            activation not in config["systems"].get(system, ()) or
            seed not in config["seeds"] or
            gate["status"] != "PASS_LRKZ_V97_EXACT_TRAIN_TRACE_TARGET_REPLAY" or
            not gate["target_reliability_gate_pass"] or
            target_summary["status"] != "LRKZ_V97_EXACT_DOUBLE_TRACE_TRAIN_TARGETS_BUILT" or
            not target_summary["target_reliability_gate_pass"] or
            target_summary["source_hashes"]["targets"] != sha(target_path) or
            not device.startswith("cuda:") or not torch.cuda.is_available()):
        raise ValueError("V106 frozen factorial training protocol invalid")
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    dataset_path, original_target_path, original_audit_path = source_paths(
        workspace, root, source, system)
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train_ids, val_ids, test_ids = (data[key].astype(int) for key in
                                        ("train", "val", "test"))
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(target_path, allow_pickle=False) as bank:
        indices, centers, rho_target, pi_bank, projectors = (bank[key] for key in
            ("center_indices", "centers", "rho", "pi", "projectors"))
    rank = config["rank_by_system"][system]
    if (not np.array_equal(q[indices], centers) or
            not np.isin(indices, train_ids).all() or
            np.intersect1d(indices, val_ids).size or
            np.intersect1d(indices, test_ids).size or
            pi_bank.shape != (4, len(indices), 2) or
            abs(float(np.trace(projectors[0])) - rank) > 1e-8):
        raise ValueError("V99 exact target center/rank isolation invalid")
    projector_index = seed + 1
    projector = projectors[projector_index]
    if (not np.allclose(projector @ projector, projector, atol=1e-10, rtol=0) or
            abs(float(np.trace(projector)) - rank) > 1e-8):
        raise ValueError("V99 rank-matched projector invalid")
    pi_target = np.full((len(indices), 2), .5)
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
    model.log_allocation_temperature.requires_grad_(False)
    split = np.random.default_rng(
        config["geometry_split_seed"] + seed).permutation(len(indices))
    train_count = int(config["geometry_center_train_fraction"] * len(indices))
    geometry_train, geometry_val = split[:train_count], split[train_count:]
    if len(geometry_val) < 1:
        raise ValueError("V99 geometry validation split empty")
    pi_mean = pi_target[geometry_train].mean(axis=0)
    with torch.no_grad():
        model.pi_head.weight.zero_()
        model.pi_head.bias.copy_(torch.as_tensor(np.log(pi_mean),
                                                 dtype=torch.float32, device=device))
        model.log_allocation_temperature.zero_()
    xc = torch.as_tensor(x[indices], device=device)
    rt = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pt = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    rho_var = max(float(np.var(rho_target[geometry_train])), 1e-8)
    pi_var = max(float(np.var(pi_target[geometry_train, 0])), 1e-8)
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
            rho_loss = (rho_hat - rt[batch]).square().mean() / rho_var
            pi_loss = (pi_hat - pt[batch]).square().mean() / pi_var
            loss = rho_loss + pi_loss
            if not torch.isfinite(loss):
                raise ValueError("V99 nonfinite descriptor loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(descriptor_params,
                                           stage_a["gradient_clip_norm"])
            optimizer_a.step()
        model.eval()
        with torch.no_grad():
            rho_hat, pi_hat = descriptor_heads(model, xc[geometry_val])
            score = float((((rho_hat - rt[geometry_val]).square().mean() / rho_var) +
                           ((pi_hat - pt[geometry_val]).square().mean() / pi_var)).cpu())
        if score < best_a:
            best_a, best_a_epoch = score, epoch
            best_a_state = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
    if best_a_state is None:
        raise ValueError("V99 descriptor stage selected no checkpoint")
    model.load_state_dict(best_a_state)
    model.eval()
    with torch.no_grad():
        rho_hat, pi_hat = descriptor_heads(model, xc[geometry_val])
        rho_rmse = float((rho_hat - rt[geometry_val]).square().mean().sqrt().cpu())
        pi_rmse = float((pi_hat - pt[geometry_val]).square().mean().sqrt().cpu())
        uniform_deviation = float((pi_hat - .5).abs().max().cpu())
    constant_pi_rmse = float(np.mean((pi_target[geometry_val, 0] -
                                      pi_target[geometry_train, 0].mean()) ** 2) ** .5)
    if uniform_deviation > config["uniform_realized_allocation_tolerance"]:
        raise ValueError("V99 exact U allocation changed in descriptor stage")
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
                raise ValueError("V99 nonfinite prediction loss")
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
        raise ValueError("V99 prediction stage selected no checkpoint")
    model.load_state_dict(best_b_state)
    model = model.double().eval().cpu()
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.from_numpy(x[val_ids[start:start + 256]]).double()).numpy()
            for start in range(0, len(val_ids), 256)])
        _, aux = model(torch.from_numpy(x[val_ids[:min(256, len(val_ids))]]).double(),
                       return_aux=True)
    if abs(float(np.mean((prediction - y[val_ids]) ** 2)) - best_b) > 5e-8:
        raise ValueError("V99 validation checkpoint replay failed")
    if (float((aux["pi"] - .5).abs().max()) >
            config["uniform_realized_allocation_tolerance"]):
        raise ValueError("V99 exact U allocation changed in prediction stage")
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_b_state, "system": system,
                "activation": activation, "variant": variant, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint_path)
    report = {"status": "LRKZ_V106_RANDOM_PROJECTOR_EXACT_UNIFORM_CHECKPOINT",
              "system": system, "activation": activation,
              "variant": variant, "seed": seed,
              "descriptor_stage_epochs_completed": stage_a["epochs"],
              "descriptor_best_epoch": best_a_epoch,
              "descriptor_val_loss": best_a,
              "descriptor_val_rho_rmse": rho_rmse,
              "descriptor_val_pi_rmse": pi_rmse,
              "descriptor_val_pi_constant_rmse": constant_pi_rmse,
              "descriptor_val_pi_fit_ratio": pi_rmse / max(constant_pi_rmse, 1e-12),
              "descriptor_val_uniform_max_abs_deviation": uniform_deviation,
              "prediction_stage_epochs_completed": stage_b["epochs"],
              "prediction_best_epoch": best_b_epoch,
              "validation_mse": best_b,
              "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
              "stage_b_trainable_parameters": sum(parameter.numel() for parameter in trainable),
              "training_wall_sec": time.perf_counter() - started,
              "test_or_holdout_used_for_training_or_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "reference_training_config": sha(reference_path),
                                "reference_training_audit": sha(reference_audit_path),
                                "source_protocol": sha(source_path),
                                "dataset": sha(dataset_path),
                                "old_targets": sha(original_target_path),
                                "old_target_verification": sha(original_audit_path),
                                "exact_targets": sha(target_path),
                                "exact_target_summary": sha(target_summary_path),
                                "exact_target_verification": sha(gate_path),
                                "model_v68": sha(root / "rebuttal/model_v68.py"),
                                "model_v69": sha(root / "rebuttal/model_v69.py"),
                                "training_code": sha(Path(__file__)),
                                "checkpoint": sha(checkpoint_path)}}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("system", "activation", "variant"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    report = train(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve(),
                   args.system, args.activation, args.variant,
                   args.seed, args.device)
    print(json.dumps({key: report[key] for key in
                      ("system", "activation", "variant", "seed",
                       "descriptor_val_pi_fit_ratio", "validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
