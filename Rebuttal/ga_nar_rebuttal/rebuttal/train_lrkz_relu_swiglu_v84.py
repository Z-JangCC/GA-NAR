"""Train missing ReLU/SwiGLU P/R/U cells with their frozen family recipes."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.evaluate_lrkz_common_grid_v80 import create_model, source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system, source_family
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def budget_for(root: Path, config: dict, family: str) -> dict:
    if family == "original":
        reference = json.loads((root / config["source_v70_protocol"]).read_text())
        return {key: reference[key] for key in
                ("epochs", "batch_size", "auxiliary_center_batch_size",
                 "learning_rate", "weight_decay", "gradient_clip_norm",
                 "rho_loss_weight", "pi_loss_weight")}
    source_key = "source_v74_protocol" if family == "v74" else "source_v76_protocol"
    return json.loads((root / config[source_key]).read_text())["training"]


def train(workspace: Path, root: Path, config_path: Path, output: Path,
          system: str, activation: str, variant: str, seed: int,
          device: str) -> dict:
    config = json.loads(config_path.read_text())
    common_path = root / config["source_common_grid"]
    common = json.loads(common_path.read_text())
    missing = {**config["missing_original_settings"],
               **config["missing_extension_settings"]}
    if (config["protocol_id"] != "LRKZ_TEN_SYSTEM_RELU_SWIGLU_COMPLETION_V84" or
            config["status"] != "FROZEN_BEFORE_V84_TRAINING_AND_V85_HOLDOUT" or
            config["new_model_count"] != 144 or
            config["completed_model_count_after_training"] != 360 or
            config["common_activations"] != ["relu", "gelu", "softplus", "swiglu"] or
            common["activations"] != ["gelu", "softplus"] or
            not config["use_original_v70_training_recipe"] or
            not config["use_extension_v74_v76_training_recipe"] or
            not config["same_architecture_capacity_and_budget_all_arms_within_setting"] or
            not config["train_centers_only"] or
            not config["new_holdout_after_all_models_freeze"] or
            config["test_or_holdout_used_for_training_or_selection"] or
            activation not in missing.get(system, ()) or
            variant not in config["variants"] or seed not in config["seeds"] or
            not device.startswith("cuda:") or not torch.cuda.is_available()):
        raise ValueError("V84 frozen four-activation completion protocol invalid")
    family = source_family(common, system)
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    norm, projectors, spec, dataset_path, geometry_path = source_data(
        workspace, root, common, system)
    with np.load(geometry_path, allow_pickle=False) as bank:
        indices, centers, rho_target, pi_bank = (bank[key] for key in
            ("center_indices", "centers", "rho", "pi"))
    with np.load(dataset_path, allow_pickle=False) as data:
        if family == "original":
            q, z = data["q"], data["z"]
            train_ids, val_ids, test_ids = (data[key].astype(int) for key in
                                            ("train", "val", "test"))
            q_train, z_train = q[train_ids], z[train_ids]
            q_val, z_val = q[val_ids], z[val_ids]
            if (not np.isin(indices, train_ids).all() or
                    np.intersect1d(indices, val_ids).size or
                    np.intersect1d(indices, test_ids).size or
                    not np.array_equal(centers, q[indices])):
                raise ValueError("V84 original train-center leakage")
            center_q = q[indices]
        else:
            q_train, z_train = data["q_train"], data["z_train"]
            q_val, z_val = data["q_val"], data["z_val"]
            if not np.array_equal(centers, q_train[indices]):
                raise ValueError("V84 extension train-center mismatch")
            center_q = centers
    projector_index = seed + 1 if variant == "projector_random" else 0
    pi_target = (np.full((len(indices), 2), .5) if variant == "allocation_uniform"
                 else pi_bank[projector_index])
    budget = budget_for(root, config, family)
    if budget["epochs"] != (400 if family == "original" else 250):
        raise ValueError("V84 family epoch budget changed")
    x_train = ((q_train - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
    y_train = ((z_train - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
    x_val = ((q_val - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
    y_val = ((z_val - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
    x_center = ((center_q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = json.loads((root / config["source_v70_protocol"]).read_text())
    model = create_model(q_train.shape[1], z_train.shape[1],
                         projectors[projector_index], activation, spec,
                         original, system).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=budget["learning_rate"],
                                  weight_decay=budget["weight_decay"])
    xt, yt, xv, yv, xc = (torch.as_tensor(array, device=device) for array in
                           (x_train, y_train, x_val, y_val, x_center))
    rt = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pt = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_mse, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(budget["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(xt))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(xc))
        model.train()
        for step, start in enumerate(range(0, len(order), budget["batch_size"])):
            batch = order[start:start + budget["batch_size"]]
            center_batch = center_order[
                np.arange(step * budget["auxiliary_center_batch_size"],
                          (step + 1) * budget["auxiliary_center_batch_size"]) % len(xc)]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xt[batch])
            _, aux = model(xc[center_batch], return_aux=True)
            mse = (prediction - yt[batch]).square().mean()
            rho_loss = (aux["rho"] - rt[center_batch]).square().mean()
            pi_loss = .5 * (aux["pi"].clamp_min(0).sqrt() -
                            pt[center_batch].clamp_min(0).sqrt()).square().sum(-1).mean()
            loss = (mse + budget["rho_loss_weight"] * rho_loss +
                    budget["pi_loss_weight"] * pi_loss)
            if not torch.isfinite(loss):
                raise ValueError("V84 nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), budget["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = float((model(xv) - yv).square().mean().cpu())
        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("V84 no validation-selected checkpoint")
    model.load_state_dict(best_state)
    model = model.double().eval().cpu()
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.from_numpy(x_val[start:start + 128]).double()).numpy()
            for start in range(0, len(x_val), 128)])
    if abs(float(np.mean((prediction - y_val) ** 2)) - best_mse) > 5e-8:
        raise ValueError("V84 validation replay failed")
    physical = prediction * norm["z_scale"] + norm["z_mean"]
    if system == "ieee118_acpf":
        full = np.empty((len(q_val), int(norm["original_output_dimension"])))
        full[:, norm["retained_output_indices"].astype(int)] = physical
        full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
        physical = full
    physics = load_system(root, common, system)
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(physical, q_val)])
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "variant": variant,
                "seed": seed, "protocol_id": config["protocol_id"]}, checkpoint_path)
    report = {"status": "LRKZ_V84_FOUR_ACTIVATION_COMPLETION_CHECKPOINT",
              "system": system, "activation": activation,
              "variant": variant, "seed": seed, "family": family,
              "best_epoch": best_epoch, "validation_mse": best_mse,
              "validation_residual": float(residual.mean()),
              "epochs_completed": budget["epochs"],
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "training_wall_sec": time.perf_counter() - started,
              "test_or_holdout_used_for_training_or_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "common_protocol": sha(common_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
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
    report = train(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve(),
                   args.system, args.activation, args.variant,
                   args.seed, args.device)
    print(json.dumps({key: report[key] for key in
                      ("system", "activation", "variant", "seed",
                       "validation_mse", "validation_residual")}, indent=2))


if __name__ == "__main__":
    main()
