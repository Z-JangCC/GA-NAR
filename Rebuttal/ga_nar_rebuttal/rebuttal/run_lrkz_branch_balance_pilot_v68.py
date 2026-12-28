"""Matched train/validation pilot for branch-balanced physical controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model_v68 import BranchBalancedGANR
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, variant: str, candidate: str,
        seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    source = json.loads((root / config["source_protocol"]).read_text())
    if (config["protocol_id"] != "LRKZ_BRANCH_BALANCE_DEVELOPMENT_PILOT_V68" or
            config["status"] != "FROZEN_BEFORE_V68_PILOT_TRAINING" or
            not config["development_only"] or config["test_or_holdout_used"] or
            activation not in config["systems"].get(system, ()) or
            variant not in config["variants"] or candidate not in config["candidates"] or
            seed not in config["seeds"] or not device.startswith("cuda:") or
            not torch.cuda.is_available()):
        raise ValueError("V68 development protocol invalid")
    folder = output / system / activation / variant / candidate / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    dataset_path, target_path, verified_path = source_paths(workspace, root, source, system)
    verified = json.loads(verified_path.read_text())
    if (verified["source_hashes"]["targets"] != sha(target_path) or
            verified["rank"] != source["rank_by_system"][system]):
        raise ValueError("V68 target bank invalid")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        train, val, test = (dataset[k].astype(int) for k in ("train", "val", "test"))
        q_mean, q_scale, z_mean, z_scale = (dataset[k] for k in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        if system == "ieee118_acpf":
            retained = dataset["retained_output_indices"].astype(int)
            removed = dataset["removed_output_indices"].astype(int)
            fixed = dataset["fixed_output_values"]
            full_dim = int(dataset["original_output_dimension"])
    with np.load(target_path, allow_pickle=False) as bank:
        centers, indices, rho, pi, projectors = (bank[k] for k in
                                                 ("centers", "center_indices", "rho", "pi", "projectors"))
    if (not np.array_equal(centers, q[indices]) or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size):
        raise ValueError("V68 geometry center leakage")
    projector_index = seed + 1 if variant == "projector_random" else 0
    projector = projectors[projector_index]
    pi_target = (np.full((len(indices), 2), .5) if variant == "allocation_uniform"
                 else pi[projector_index])
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = BranchBalancedGANR(
        q.shape[1], z.shape[1], projector, activation,
        adapter_scale=config["adapter_scale"],
        allocation_temperature=config["candidates"][candidate]["allocation_temperature"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    x_train = torch.as_tensor(x[train], device=device)
    y_train = torch.as_tensor(y[train], device=device)
    x_val = torch.as_tensor(x[val], device=device)
    y_val = torch.as_tensor(y[val], device=device)
    x_center = torch.as_tensor(x[indices], device=device)
    rho_center = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_mse, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        centers_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(indices))
        model.train()
        for step, start in enumerate(range(0, len(order), config["batch_size"])):
            batch = order[start:start + config["batch_size"]]
            center_batch = centers_order[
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
                raise ValueError("V68 nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = float((model(x_val) - y_val).square().mean().cpu())
        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model = model.double().eval().cpu()
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.from_numpy(x[val[start:start + 256]]).double()).numpy()
            for start in range(0, len(val), 256)])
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
        raise ValueError("V68 best validation checkpoint failed replay")
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "activation": activation,
                "variant": variant, "candidate": candidate, "seed": seed}, checkpoint)
    result = {
        "status": "LRKZ_V68_MATCHED_DEVELOPMENT_VALIDATION_ONLY",
        "system": system, "activation": activation, "variant": variant,
        "candidate": candidate, "seed": seed, "best_epoch": best_epoch,
        "validation_mse": best_mse, "validation_residual": float(residual.mean()),
        "validation_residual_sd": float(residual.std(ddof=1)),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epochs_completed": config["epochs"], "training_wall_sec": time.perf_counter() - started,
        "test_or_holdout_used": False,
        "source_hashes": {"config": sha(config_path), "source_config": sha(root / config["source_protocol"]),
                          "dataset": sha(dataset_path), "targets": sha(target_path),
                          "model": sha(root / "rebuttal/model_v68.py"),
                          "runner": sha(Path(__file__)), "checkpoint": sha(checkpoint)},
    }
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("system", "activation", "variant", "candidate"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                 args.out.resolve(), args.system, args.activation, args.variant,
                 args.candidate, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "candidate",
                       "validation_mse", "validation_residual")}, indent=2))


if __name__ == "__main__":
    main()
