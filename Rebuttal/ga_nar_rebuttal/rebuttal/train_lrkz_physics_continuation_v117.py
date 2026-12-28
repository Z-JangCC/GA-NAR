"""Matched P/R/exact-U physics-loss continuation on two pilot settings."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.torch_ieee_residual import IEEE118TorchResidual
from rebuttal.torch_heat_residual_v118 import HeatFEMTorchResidual


def physics_module(workspace: Path, system: str, norm: dict, device: str):
    if system == "ieee118_acpf":
        return IEEE118TorchResidual(norm["retained_output_indices"],
                                    norm["removed_output_indices"],
                                    norm["fixed_output_values"]).to(device)
    return HeatFEMTorchResidual(norm["z_mean"], norm["z_scale"])


def residual_tensor(model: CalibratedGANR, x: torch.Tensor,
                    q: torch.Tensor, norm: dict, physics, system: str) -> torch.Tensor:
    prediction = model(x)
    if system == "ieee118_acpf":
        physical = prediction.double() * torch.as_tensor(
            norm["z_scale"], dtype=torch.float64, device=x.device) + torch.as_tensor(
            norm["z_mean"], dtype=torch.float64, device=x.device)
        return physics(physical, q.double())
    return physics(prediction, q)


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, variant: str, seed: int,
        device: str) -> dict:
    cfg = json.loads(config_path.read_text())
    full = json.loads((root / cfg["source_full_grid"]).read_text())
    old = json.loads((root / full["source_original_training_protocol"]).read_text())
    source = json.loads((root / old["source_training_data_protocol"]).read_text())
    if (cfg["protocol_id"] != "LRKZ_V117_MATCHED_PHYSICS_CONTINUATION_PILOT" or
            activation not in cfg["systems"].get(system, ()) or
            variant not in cfg["variants"] or seed not in cfg["seeds"] or
            cfg["test_inputs_or_labels_used_for_selection"] or
            not cfg["same_weights_and_budget_within_system_all_arms"] or
            not cfg["no_test_generation_in_pilot"] or
            not torch.cuda.is_available()):
        raise ValueError("V117 pilot protocol invalid")
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    source_root = root / full["original_model_root"]
    source_folder = source_root / system / activation / variant / str(seed)
    checkpoint_path = source_folder / "checkpoint.pt"
    source_metric_path = source_folder / "metrics.json"
    source_metric = json.loads(source_metric_path.read_text())
    if (source_metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
            source_metric["source_hashes"]["checkpoint"] != sha(checkpoint_path)):
        raise ValueError("V117 source model invalid")
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    with np.load(dataset_path, allow_pickle=False) as data:
        norm = {key: data[key] for key in data.files}
    with np.load(root / old["target_root"] / system / "targets.npz",
                 allow_pickle=False) as bank:
        projector = bank["projectors"][seed + 1 if variant == "projector_random" else 0]
    q, z = norm["q"], norm["z"]
    x = ((q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
    y = ((z - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
    train_ids = norm["train"].astype(int)
    val_ids = norm["val"].astype(int)
    probe_ids = val_ids[:cfg["validation_physics_count"]]
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = CalibratedGANR(q.shape[1], y.shape[1], projector, activation,
                           adapter_scale=old["stage_b"]["adapter_scale"],
                           allocation_temperature=1.0).to(device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"], strict=True)
    for module in (model.dominant_encoder, model.complement_encoder,
                   model.controller, model.rho_head, model.pi_head):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    model.log_allocation_temperature.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if sum(p.numel() for p in trainable) != source_metric["stage_b_trainable_parameters"]:
        raise ValueError("V117 matched capacity invalid")
    physics = physics_module(workspace, system, norm, device)
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    xt = torch.as_tensor(x[train_ids], device=device)
    yt = torch.as_tensor(y[train_ids], device=device)
    qt = torch.as_tensor(q[train_ids], device=device)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    xp = torch.as_tensor(x[probe_ids], device=device)
    qp = torch.as_tensor(q[probe_ids], device=device)
    best, best_epoch, best_state = float("inf"), -1, None
    candidates = []
    started = time.perf_counter()
    for epoch in range(cfg["epochs"] + 1):
        if epoch % cfg["validation_interval_epochs"] == 0:
            model.eval()
            with torch.no_grad():
                mse = float((model(xv) - yv).square().mean().cpu())
                phys = residual_tensor(model, xp, qp, norm, physics, system)
                residual = float(torch.linalg.vector_norm(phys, dim=1).mean().cpu() /
                                 math.sqrt(phys.shape[1]))
            eligible = mse <= source_metric["validation_mse"] * cfg[
                "validation_mse_tolerance_vs_source"] + 1e-12
            candidates.append({"epoch": epoch, "validation_mse": mse,
                               "validation_residual": residual,
                               "mse_eligible": eligible})
            if eligible and residual < best:
                best, best_epoch = residual, epoch
                best_state = {key: value.detach().cpu().clone()
                              for key, value in model.state_dict().items()}
        if epoch == cfg["epochs"]:
            break
        order = np.random.default_rng(seed * 1000003 + epoch + 1170).permutation(len(train_ids))
        model.train()
        for start in range(0, len(order), cfg["batch_size"]):
            batch = order[start:start + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            pred = model(xt[batch])
            mse_loss = (pred - yt[batch]).square().mean()
            physical = residual_tensor(model, xt[batch], qt[batch], norm,
                                       physics, system)
            physics_loss = physical.square().mean()
            loss = mse_loss + cfg["physics_loss_weight_by_system"][system] * physics_loss
            if not torch.isfinite(loss):
                raise ValueError("V117 nonfinite physics loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip_norm"])
            optimizer.step()
    if best_state is None:
        raise ValueError("V117 no validation checkpoint")
    folder.mkdir(parents=True)
    final_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "variant": variant, "seed": seed,
                "protocol_id": cfg["protocol_id"]}, final_path)
    report = {"status": "LRKZ_V117_MATCHED_PHYSICS_CONTINUATION_PILOT_MODEL",
              "system": system, "activation": activation, "variant": variant,
              "seed": seed, "epochs_completed": cfg["epochs"],
              "selected_epoch": best_epoch, "validation_residual": best,
              "validation_mse": next(row["validation_mse"] for row in candidates
                                     if row["epoch"] == best_epoch),
              "source_validation_mse": source_metric["validation_mse"],
              "candidates": candidates,
              "trainable_parameters": sum(p.numel() for p in trainable),
              "training_wall_sec": time.perf_counter() - started,
              "test_inputs_or_labels_used_for_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "source_checkpoint": sha(checkpoint_path),
                                "source_metrics": sha(source_metric_path),
                                "dataset": sha(dataset_path),
                                "code": sha(Path(__file__)),
                                "checkpoint": sha(final_path)}}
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
    result = run(args.workspace.resolve(), args.root.resolve(),
                 args.config.resolve(), args.out.resolve(), args.system,
                 args.activation, args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "seed",
                       "selected_epoch", "validation_residual",
                       "validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
