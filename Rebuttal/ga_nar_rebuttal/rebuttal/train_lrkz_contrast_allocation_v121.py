"""Train one matched contrast-calibrated branch adapter on a V119 backbone."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v121 import ContrastCalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.train_lrkz_shared_backbone_v119 import (
    DESCRIPTOR_MODULES, data_for, physical_residual, standardized,
)


def train(workspace: Path, root: Path, config_path: Path, output: Path,
          system: str, activation: str, variant: str, seed: int,
          device: str) -> dict:
    cfg = json.loads(config_path.read_text())
    base_cfg = json.loads((root / cfg["source_shared_backbone_protocol"]).read_text())
    prior = json.loads((root / base_cfg["source_training_protocol"]).read_text())
    if (cfg["protocol_id"] != "LRKZ_V121_TRAIN_ONLY_ALLOCATION_CONTRAST_PILOT"
            or activation not in cfg["systems"].get(system, ())
            or variant not in cfg["variants"] or seed not in cfg["seeds"]
            or cfg["test_inputs_or_labels_used_for_training_or_selection"]
            or not cfg["no_test_generation_in_pilot"]
            or not torch.cuda.is_available()):
        raise ValueError("V121 protocol invalid")
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    backbone_path = (root / cfg["source_shared_backbone_root"] /
                     "backbones" / system / activation / str(seed) / "checkpoint.pt")
    source_folder = (root / base_cfg["source_model_root"] /
                     system / activation / variant / str(seed))
    descriptor_path = source_folder / "checkpoint.pt"
    source_metric = json.loads((source_folder / "metrics.json").read_text())
    if (source_metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT"
            or source_metric["source_hashes"]["checkpoint"] != sha(descriptor_path)):
        raise ValueError("V121 descriptor source invalid")
    norm, dataset_path = data_for(workspace, root, prior, system)
    x, y, train_ids, val_ids = standardized(norm)
    with np.load(root / prior["target_root"] / system / "targets.npz",
                 allow_pickle=False) as bank:
        index = seed + 1 if variant == "projector_random" else 0
        projector = bank["projectors"][index]
        target = bank["pi"][index, :, 0]
    order = np.random.default_rng(prior["geometry_split_seed"] + seed).permutation(len(target))
    target = target[order[:int(cfg["allocation_stats_training_fraction"] * len(target))]]
    mean = .5 if variant == "allocation_uniform_exact" else float(target.mean())
    sd = 0.0 if variant == "allocation_uniform_exact" else float(target.std())
    torch.manual_seed(seed + 119100)
    torch.set_num_threads(1)
    model = ContrastCalibratedGANR(
        x.shape[1], y.shape[1], projector, activation,
        adapter_scale=cfg["adapter_scale"], allocation_temperature=1.0,
        allocation_mean=mean, allocation_sd=sd,
        allocation_gain=cfg["allocation_gain"],
        exact_uniform=variant == "allocation_uniform_exact").to(device)
    source_state = torch.load(descriptor_path, map_location="cpu", weights_only=True)["state_dict"]
    for name in DESCRIPTOR_MODULES:
        prefix = name + "."
        getattr(model, name).load_state_dict({
            key[len(prefix):]: value for key, value in source_state.items()
            if key.startswith(prefix)}, strict=True)
    baseline = torch.load(backbone_path, map_location="cpu", weights_only=True)["state_dict"]
    model.backbone.load_state_dict(baseline, strict=True)
    for name in ("backbone", *DESCRIPTOR_MODULES):
        for parameter in getattr(model, name).parameters():
            parameter.requires_grad_(False)
    model.log_allocation_temperature.requires_grad_(False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    xt = torch.as_tensor(x[train_ids], device=device)
    yt = torch.as_tensor(y[train_ids], device=device)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    best, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(cfg["adapter_epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch + 119100).permutation(len(train_ids))
        model.train()
        for start in range(0, len(order), cfg["batch_size"]):
            batch = order[start:start + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(xt[batch]) - yt[batch]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("V121 nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mse = float((model(xv) - yv).square().mean().cpu())
        if mse < best:
            best, best_epoch = mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    model.load_state_dict(best_state, strict=True)
    model.eval()
    probe = val_ids[:cfg["validation_physics_count"]]
    residual = physical_residual(model, x[probe], norm["q"][probe], norm, system, device)
    with torch.no_grad():
        _, aux = model(torch.as_tensor(x[probe[:32]], device=device), return_aux=True)
    uniform = float((aux["pi"] - .5).abs().max().cpu())
    if (variant == "allocation_uniform_exact"
            and uniform > prior["uniform_realized_allocation_tolerance"]):
        raise ValueError("V121 exact U allocation changed")
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "variant": variant, "seed": seed}, checkpoint_path)
    result = {"status": "LRKZ_V121_CONTRAST_ALLOCATION_ADAPTER_TRAINED",
              "system": system, "activation": activation, "variant": variant,
              "seed": seed, "epochs_completed": cfg["adapter_epochs"],
              "best_epoch": best_epoch, "validation_mse": best,
              "validation_residual": residual, "allocation_train_mean": mean,
              "allocation_train_sd": sd, "uniform_max_abs_deviation": uniform,
              "trainable_parameters": sum(p.numel() for p in parameters),
              "wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "source_descriptor": sha(descriptor_path),
                                "shared_backbone": sha(backbone_path),
                                "architecture": sha(root / "rebuttal/model_v121.py"),
                                "code": sha(Path(__file__)),
                                "checkpoint": sha(checkpoint_path)}}
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("system", "activation", "variant"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = train(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve(), args.system,
                   args.activation, args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "seed",
                       "validation_mse", "validation_residual")}, indent=2))


if __name__ == "__main__":
    main()
