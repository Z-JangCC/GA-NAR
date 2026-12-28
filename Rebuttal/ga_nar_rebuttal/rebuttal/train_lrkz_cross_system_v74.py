"""Train one matched P/R/U model on a V74 extension system."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.build_lrkz_cross_system_data_v74 import load_system, sha
from rebuttal.model_v69 import CalibratedGANR


def train(root: Path, config_path: Path, data_root: Path, geometry_root: Path,
          output: Path, system_name: str, activation: str, variant: str,
          seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_FOUR_SYSTEM_PHYSICAL_ORIGIN_EXTENSION_V74" or
            config["status"] != "FROZEN_BEFORE_V74_GEOMETRY_AND_MODEL_OUTCOMES" or
            system_name not in config["systems"] or
            activation not in config["activations"] or
            variant not in config["variants"] or seed not in config["seeds"] or
            not config["train_only_geometry"] or
            not config["same_architecture_and_budget_all_arms"] or
            not config["generate_holdout_after_all_models_freeze"] or
            config["test_or_holdout_used_for_selection"] or
            not device.startswith("cuda:") or not torch.cuda.is_available()):
        raise ValueError("V74 matched training protocol invalid")
    folder = output / system_name / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    data_path = data_root / system_name / "train_val.npz"
    data_manifest_path = data_root / system_name / "manifest.json"
    geometry_path = geometry_root / system_name / "targets.npz"
    geometry_manifest_path = geometry_root / system_name / "manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text())
    geometry_manifest = json.loads(geometry_manifest_path.read_text())
    if (data_manifest["source_hashes"]["data"] != sha(data_path) or
            geometry_manifest["status"] != "LRKZ_V74_TRAIN_ONLY_GEOMETRY_NUMERIC_GATE_PASS" or
            geometry_manifest["source_hashes"]["targets"] != sha(geometry_path) or
            geometry_manifest["source_hashes"]["train_val_data"] != sha(data_path) or
            geometry_manifest["source_hashes"]["config"] != sha(config_path)):
        raise ValueError("V74 data or geometry source changed")
    with np.load(data_path, allow_pickle=False) as data:
        q_train, z_train, q_val, z_val = (data[key] for key in
                                         ("q_train", "z_train", "q_val", "z_val"))
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(geometry_path, allow_pickle=False) as geometry:
        indices, centers, rho_target, pi_bank, projectors = (geometry[key] for key in
            ("center_indices", "centers", "rho", "pi", "projectors"))
    if (not np.array_equal(centers, q_train[indices]) or
            len(indices) != config["geometry_centers"] or
            projectors.shape != (4, q_train.shape[1], q_train.shape[1])):
        raise ValueError("V74 train-center geometry mismatch")
    projector_index = seed + 1 if variant == "projector_random" else 0
    projector = projectors[projector_index]
    pi_target = (np.full((len(indices), 2), .5) if variant == "allocation_uniform"
                 else pi_bank[projector_index])
    x_train = ((q_train - q_mean) / q_scale).astype(np.float32)
    y_train = ((z_train - z_mean) / z_scale).astype(np.float32)
    x_val = ((q_val - q_mean) / q_scale).astype(np.float32)
    y_val = ((z_val - z_mean) / z_scale).astype(np.float32)
    model_spec, budget = config["model"], config["training"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = CalibratedGANR(
        q_train.shape[1], z_train.shape[1], projector, activation,
        hidden_dim=model_spec["hidden_dim"], ff_width=model_spec["ff_width"],
        layers=model_spec["layers"], adapter_dim=model_spec["adapter_dim"],
        controller_dim=model_spec["controller_dim"],
        adapter_rank=model_spec["adapter_rank"],
        adapter_scale=model_spec["adapter_scale"],
        allocation_temperature=model_spec["allocation_temperature"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=budget["learning_rate"],
                                  weight_decay=budget["weight_decay"])
    xt, yt, xv, yv, xc = (torch.as_tensor(array, device=device) for array in
                           (x_train, y_train, x_val, y_val, x_train[indices]))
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
                raise ValueError("V74 nonfinite training loss")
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
        raise ValueError("V74 no selected checkpoint")
    model.load_state_dict(best_state)
    temperature = float(model.log_allocation_temperature.exp().detach().cpu())
    model = model.double().eval().cpu()
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.from_numpy(x_val[start:start + 128]).double()).numpy()
            for start in range(0, len(x_val), 128)])
    if abs(best_mse - float(np.mean((prediction - y_val) ** 2))) > 5e-8:
        raise ValueError("V74 selected validation checkpoint failed replay")
    physical = prediction * z_scale + z_mean
    system = load_system(root, config, system_name)
    residual = np.asarray([
        np.linalg.norm(system.residual(state, parameter)) /
        math.sqrt(system.state_dimension)
        for state, parameter in zip(physical, q_val)])
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system_name,
                "activation": activation, "variant": variant,
                "seed": seed, "protocol_id": config["protocol_id"]}, checkpoint)
    report = {"status": "LRKZ_V74_MATCHED_TRAIN_VALIDATION_CHECKPOINT",
              "system": system_name, "activation": activation,
              "variant": variant, "seed": seed,
              "best_epoch": best_epoch, "validation_mse": best_mse,
              "validation_residual": float(residual.mean()),
              "learned_temperature": temperature,
              "epochs_completed": budget["epochs"],
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "training_wall_sec": time.perf_counter() - started,
              "test_or_holdout_used_for_training_or_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "train_val_data": sha(data_path),
                                "geometry": sha(geometry_path),
                                "geometry_manifest": sha(geometry_manifest_path),
                                "model_v68": sha(root / "rebuttal/model_v68.py"),
                                "model_v69": sha(root / "rebuttal/model_v69.py"),
                                "runner": sha(Path(__file__)),
                                "checkpoint": sha(checkpoint)}}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "data-root", "geometry-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("system", "activation", "variant"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = train(args.root.resolve(), args.config.resolve(),
                   args.data_root.resolve(), args.geometry_root.resolve(),
                   args.out.resolve(), args.system, args.activation,
                   args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "seed",
                       "validation_mse", "validation_residual")}, indent=2))


if __name__ == "__main__":
    main()
