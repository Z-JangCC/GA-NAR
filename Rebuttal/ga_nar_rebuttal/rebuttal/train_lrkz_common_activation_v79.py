"""Complete GELU/Softplus P/R/U coverage using the V70 training recipe."""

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


MATCHED_KEYS = ("variants", "seeds", "initial_temperature_by_system", "epochs",
                "batch_size", "auxiliary_center_batch_size", "learning_rate",
                "weight_decay", "gradient_clip_norm", "adapter_scale",
                "rho_loss_weight", "pi_loss_weight")


def train(workspace: Path, root: Path, config_path: Path, output: Path,
          system: str, activation: str, variant: str, seed: int,
          device: str) -> dict:
    config = json.loads(config_path.read_text())
    reference_path = root / config["matched_training_reference"]
    reference = json.loads(reference_path.read_text())
    source_path = root / config["source_protocol"]
    source = json.loads(source_path.read_text())
    if (config["protocol_id"] != "LRKZ_COMMON_GELU_SOFTPLUS_COMPLETION_V79" or
            config["status"] != "FROZEN_BEFORE_V79_TRAINING_AND_V80_HOLDOUT" or
            config["systems"] != {"ieee118_acpf": ["softplus"],
                                  "kuramoto64": ["softplus"],
                                  "nonlinear_heat_fem": ["gelu"]} or
            any(config[key] != reference[key] for key in MATCHED_KEYS) or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["seeds"] != [0, 1, 2] or
            not config["all_27_models_required_before_new_holdout"] or
            not config["same_architecture_capacity_and_budget_all_arms"] or
            not config["train_centers_only"] or
            config["test_or_holdout_used_for_training_or_selection"] or
            config["original_appendix_j_certified"] or
            config["submitted_architecture_unchanged"] or
            activation not in config["systems"].get(system, ()) or
            variant not in config["variants"] or seed not in config["seeds"] or
            not device.startswith("cuda:") or not torch.cuda.is_available()):
        raise ValueError("V79 common-activation protocol differs from V70")
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    dataset_path, target_path, target_verification_path = source_paths(
        workspace, root, source, system)
    target_verification = json.loads(target_verification_path.read_text())
    if (target_verification["source_hashes"]["targets"] != sha(target_path) or
            target_verification["rank"] != source["rank_by_system"][system]):
        raise ValueError("V79 train-only target bank is not verified")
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
            np.intersect1d(indices, test_ids).size):
        raise ValueError("V79 geometry center leakage")
    projector_index = seed + 1 if variant == "projector_random" else 0
    pi_target = (np.full((len(indices), 2), .5)
                 if variant == "allocation_uniform" else pi_bank[projector_index])
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = CalibratedGANR(
        q.shape[1], z.shape[1], projectors[projector_index], activation,
        adapter_scale=config["adapter_scale"],
        allocation_temperature=config["initial_temperature_by_system"][system],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    xt, yt = (torch.as_tensor(array, device=device) for array in
              (x[train_ids], y[train_ids]))
    xv, yv = (torch.as_tensor(array, device=device) for array in
              (x[val_ids], y[val_ids]))
    xc = torch.as_tensor(x[indices], device=device)
    rt = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pt = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_mse, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train_ids))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(indices))
        model.train()
        for step, start in enumerate(range(0, len(order), config["batch_size"])):
            batch = order[start:start + config["batch_size"]]
            center_batch = center_order[
                np.arange(step * config["auxiliary_center_batch_size"],
                          (step + 1) * config["auxiliary_center_batch_size"]) % len(indices)]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xt[batch])
            _, aux = model(xc[center_batch], return_aux=True)
            mse = (prediction - yt[batch]).square().mean()
            rho_loss = (aux["rho"] - rt[center_batch]).square().mean()
            pi_loss = .5 * (aux["pi"].clamp_min(0).sqrt() -
                            pt[center_batch].clamp_min(0).sqrt()).square().sum(-1).mean()
            loss = (mse + config["rho_loss_weight"] * rho_loss +
                    config["pi_loss_weight"] * pi_loss)
            if not torch.isfinite(loss):
                raise ValueError("V79 nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = float((model(xv) - yv).square().mean().cpu())
        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("V79 no validation-selected checkpoint")
    model.load_state_dict(best_state)
    learned_temperature = float(model.log_allocation_temperature.exp().detach().cpu())
    model = model.double().eval().cpu()
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.from_numpy(x[val_ids[start:start + 256]]).double()).numpy()
            for start in range(0, len(val_ids), 256)])
    if abs(float(np.mean((prediction - y[val_ids]) ** 2)) - best_mse) > 5e-8:
        raise ValueError("V79 validation replay mismatch")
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
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "variant": variant, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint_path)
    report = {
        "status": "LRKZ_V79_COMMON_ACTIVATION_VALIDATION_CHECKPOINT",
        "system": system, "activation": activation, "variant": variant,
        "seed": seed, "best_epoch": best_epoch,
        "validation_mse": best_mse,
        "validation_residual": float(residual.mean()),
        "learned_temperature": learned_temperature,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epochs_completed": config["epochs"],
        "training_wall_sec": time.perf_counter() - started,
        "test_or_holdout_used_for_training_or_selection": False,
        "source_hashes": {"config": sha(config_path),
                          "reference": sha(reference_path),
                          "source_protocol": sha(source_path),
                          "dataset": sha(dataset_path),
                          "targets": sha(target_path),
                          "model_v68": sha(root / "rebuttal/model_v68.py"),
                          "model_v69": sha(root / "rebuttal/model_v69.py"),
                          "runner": sha(Path(__file__)),
                          "checkpoint": sha(checkpoint_path)},
    }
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
    report = train(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve(), args.system,
                   args.activation, args.variant, args.seed, args.device)
    print(json.dumps({key: report[key] for key in
                      ("system", "activation", "variant", "seed",
                       "validation_mse", "validation_residual")}, indent=2))


if __name__ == "__main__":
    main()
