"""Pilot matched geometry adapters on one independently trained frozen backbone."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import ResidualBackbone
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


DESCRIPTOR_MODULES = ("dominant_encoder", "complement_encoder",
                      "controller", "rho_head", "pi_head")


def data_for(workspace: Path, root: Path, prior: dict, system: str) -> tuple[dict, Path]:
    source = json.loads((root / prior["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    with np.load(dataset_path, allow_pickle=False) as data:
        norm = {key: data[key] for key in data.files}
    return norm, dataset_path


def standardized(norm: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = ((norm["q"] - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
    y = ((norm["z"] - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
    train = norm["train"].astype(int)
    val = norm["val"].astype(int)
    if np.intersect1d(train, val).size:
        raise ValueError("V119 data split overlap")
    return x, y, train, val


def validate_config(root: Path, config_path: Path, system: str,
                    activation: str, seed: int) -> tuple[dict, dict]:
    cfg = json.loads(config_path.read_text())
    prior = json.loads((root / cfg["source_training_protocol"]).read_text())
    if (cfg["protocol_id"] != "LRKZ_V119_SHARED_FROZEN_BACKBONE_PILOT" or
            cfg["status"] != "EXPLORATORY_LOCKED_AFTER_V114_V118_BEFORE_V119_TRAINING" or
            activation not in cfg["systems"].get(system, ()) or
            seed not in cfg["seeds"] or
            cfg["test_inputs_or_labels_used_for_training_or_selection"] or
            not cfg["no_test_generation_in_pilot"] or
            not cfg["backbone_shared_by_three_arms_within_setting_seed"] or
            not cfg["adapter_initialization_shared_by_three_arms_within_setting_seed"]):
        raise ValueError("V119 pilot config invalid")
    return cfg, prior


def fit_backbone(workspace: Path, root: Path, config_path: Path, output: Path,
                 system: str, activation: str, seed: int, device: str) -> dict:
    cfg, prior = validate_config(root, config_path, system, activation, seed)
    folder = output / "backbones" / system / activation / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    norm, dataset_path = data_for(workspace, root, prior, system)
    x, y, train, val = standardized(norm)
    torch.manual_seed(seed + 119000)
    torch.set_num_threads(1)
    model = ResidualBackbone(x.shape[1], y.shape[1], activation).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["backbone_learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    xt = torch.as_tensor(x[train], device=device)
    yt = torch.as_tensor(y[train], device=device)
    xv = torch.as_tensor(x[val], device=device)
    yv = torch.as_tensor(y[val], device=device)
    best_mse, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(cfg["backbone_epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch + 119000).permutation(len(train))
        model.train()
        for start in range(0, len(order), cfg["batch_size"]):
            batch = order[start:start + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(xt[batch]) - yt[batch]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("V119 nonfinite backbone loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mse = float((model(xv) - yv).square().mean().cpu())
        if mse < best_mse:
            best_mse, best_epoch = mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("V119 no backbone state selected")
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "seed": seed}, checkpoint_path)
    report = {"status": "LRKZ_V119_SHARED_BACKBONE_TRAINED",
              "system": system, "activation": activation, "seed": seed,
              "epochs_completed": cfg["backbone_epochs"],
              "best_epoch": best_epoch, "validation_mse": best_mse,
              "trainable_parameters": sum(p.numel() for p in model.parameters()),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "code": sha(Path(__file__)),
                                "checkpoint": sha(checkpoint_path)}}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def physical_residual(model: CalibratedGANR, x: np.ndarray, q: np.ndarray,
                      norm: dict, system: str, device: str) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(x, dtype=torch.float32, device=device)).cpu().numpy()
    physical = pred * norm["z_scale"] + norm["z_mean"]
    if system == "ieee118_acpf":
        full = np.empty((len(x), int(norm["original_output_dimension"])))
        full[:, norm["retained_output_indices"].astype(int)] = physical
        full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
        physical = full
    physics = make_system(system)
    return float(np.mean([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(physical, q)]))


def fit_adapter(workspace: Path, root: Path, config_path: Path, output: Path,
                system: str, activation: str, variant: str,
                seed: int, device: str) -> dict:
    cfg, prior = validate_config(root, config_path, system, activation, seed)
    if variant not in cfg["variants"]:
        raise ValueError("V119 unknown arm")
    folder = output / "adapters" / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    backbone_folder = output / "backbones" / system / activation / str(seed)
    backbone_path = backbone_folder / "checkpoint.pt"
    backbone_metric = json.loads((backbone_folder / "metrics.json").read_text())
    if (backbone_metric["status"] != "LRKZ_V119_SHARED_BACKBONE_TRAINED" or
            backbone_metric["source_hashes"]["checkpoint"] != sha(backbone_path)):
        raise ValueError("V119 shared backbone missing")
    source_folder = (root / cfg["source_model_root"] /
                     system / activation / variant / str(seed))
    source_path = source_folder / "checkpoint.pt"
    source_metric = json.loads((source_folder / "metrics.json").read_text())
    if (source_metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
            source_metric["source_hashes"]["checkpoint"] != sha(source_path)):
        raise ValueError("V119 descriptor source invalid")
    norm, dataset_path = data_for(workspace, root, prior, system)
    x, y, train, val = standardized(norm)
    with np.load(root / prior["target_root"] / system / "targets.npz",
                 allow_pickle=False) as bank:
        projector = bank["projectors"][seed + 1 if variant == "projector_random" else 0]
    torch.manual_seed(seed + 119100)
    torch.set_num_threads(1)
    model = CalibratedGANR(x.shape[1], y.shape[1], projector, activation,
                           adapter_scale=cfg["adapter_scale"],
                           allocation_temperature=1.0).to(device)
    source_state = torch.load(source_path, map_location="cpu", weights_only=True)["state_dict"]
    for module_name in DESCRIPTOR_MODULES:
        module = getattr(model, module_name)
        prefix = module_name + "."
        module.load_state_dict({key[len(prefix):]: value for key, value in source_state.items()
                                if key.startswith(prefix)}, strict=True)
    baseline_state = torch.load(backbone_path, map_location="cpu", weights_only=True)["state_dict"]
    model.backbone.load_state_dict(baseline_state, strict=True)
    for module_name in ("backbone", *DESCRIPTOR_MODULES):
        for parameter in getattr(model, module_name).parameters():
            parameter.requires_grad_(False)
    model.log_allocation_temperature.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["adapter_learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    xt = torch.as_tensor(x[train], device=device)
    yt = torch.as_tensor(y[train], device=device)
    xv = torch.as_tensor(x[val], device=device)
    yv = torch.as_tensor(y[val], device=device)
    best_mse, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(cfg["adapter_epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch + 119100).permutation(len(train))
        model.train()
        for start in range(0, len(order), cfg["batch_size"]):
            batch = order[start:start + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(xt[batch]) - yt[batch]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("V119 nonfinite adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mse = float((model(xv) - yv).square().mean().cpu())
        if mse < best_mse:
            best_mse, best_epoch = mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("V119 no adapter state selected")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    with torch.no_grad():
        _, aux = model(torch.as_tensor(x[val[:32]], device=device), return_aux=True)
    uniform_error = float((aux["pi"] - .5).abs().max().cpu())
    if (variant == "allocation_uniform_exact" and
            uniform_error > prior["uniform_realized_allocation_tolerance"]):
        raise ValueError("V119 U allocation not exact uniform")
    probe = val[:cfg["validation_physics_count"]]
    residual = physical_residual(model, x[probe], norm["q"][probe], norm, system, device)
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "variant": variant, "seed": seed},
               checkpoint_path)
    report = {"status": "LRKZ_V119_SHARED_FROZEN_BACKBONE_ADAPTER_TRAINED",
              "system": system, "activation": activation,
              "variant": variant, "seed": seed,
              "epochs_completed": cfg["adapter_epochs"],
              "best_epoch": best_epoch,
              "validation_mse": best_mse,
              "validation_residual": residual,
              "uniform_max_abs_deviation": uniform_error,
              "trainable_parameters": sum(p.numel() for p in trainable),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "source_descriptor": sha(source_path),
                                "shared_backbone": sha(backbone_path),
                                "code": sha(Path(__file__)),
                                "checkpoint": sha(checkpoint_path)}}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("backbone", "adapter"), required=True)
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("system", "activation"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--variant", default="physics_true")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    method = fit_backbone if args.phase == "backbone" else fit_adapter
    common = (args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
              args.out.resolve(), args.system, args.activation)
    report = (method(*common, args.seed, args.device)
              if args.phase == "backbone" else
              method(*common, args.variant, args.seed, args.device))
    print(json.dumps({key: report[key] for key in ("status", "system",
                      "activation", "seed", "validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
