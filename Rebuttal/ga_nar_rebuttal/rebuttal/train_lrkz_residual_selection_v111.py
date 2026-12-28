"""Equal-budget P/R/U fine-tuning with a physical-validation endpoint."""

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


def physical_residual(model: CalibratedGANR, x: torch.Tensor, q: np.ndarray,
                      norm: dict, system: str) -> float:
    physics = make_system(system)
    model.eval()
    with torch.no_grad():
        prediction = model(x).detach().cpu().numpy().astype(np.float64)
    physical = prediction * norm["z_scale"] + norm["z_mean"]
    if system == "ieee118_acpf":
        full = np.empty((len(q), int(norm["original_output_dimension"])))
        full[:, norm["retained_output_indices"].astype(int)] = physical
        full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
        physical = full
    values = [np.linalg.norm(physics.residual(state, parameter)) /
              math.sqrt(physics.state_dimension)
              for state, parameter in zip(physical, q)]
    return float(np.mean(values))


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, variant: str, seed: int, device: str) -> dict:
    cfg = json.loads(config_path.read_text())
    prior_cfg = json.loads((root / cfg["source_training_protocol"]).read_text())
    source = json.loads((root / prior_cfg["source_training_data_protocol"]).read_text())
    audit = json.loads((root / cfg["source_model_audit"]).read_text())
    if (cfg["protocol_id"] != "LRKZ_V111_MATCHED_RESIDUAL_CHECKPOINT_SELECTION" or
            cfg["status"] != "LOCKED_BEFORE_V111_TRAINING_AND_NEW_TEST_LABELS" or
            cfg["systems"] != prior_cfg["systems"] or
            cfg["variants"] != prior_cfg["variants"] or
            cfg["seeds"] != prior_cfg["seeds"] or
            audit["status"] != "PASS_LRKZ_V99_63_EXACT_TRACE_MATCHED_CHECKPOINTS" or
            audit["models"] != 63 or not cfg["same_budget_all_arms"] or
            cfg["test_inputs_or_labels_used_for_selection"] or
            not cfg["new_test_labels_after_all_checkpoints_freeze"] or
            system not in cfg["systems"] or
            activation not in cfg["systems"][system] or
            variant not in cfg["variants"] or seed not in cfg["seeds"] or
            not device.startswith("cuda:") or not torch.cuda.is_available()):
        raise ValueError("V111 protocol or source audit invalid")
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    source_folder = (root / cfg["source_model_root"] /
                     system / activation / variant / str(seed))
    prior_metric_path = source_folder / "metrics.json"
    prior_ckpt_path = source_folder / "checkpoint.pt"
    prior_metric = json.loads(prior_metric_path.read_text())
    if (prior_metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
            prior_metric["source_hashes"]["checkpoint"] != sha(prior_ckpt_path)):
        raise ValueError("V111 source checkpoint invalid")
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    with np.load(dataset_path, allow_pickle=False) as data:
        norm = {key: data[key] for key in data.files}
    with np.load(root / prior_cfg["target_root"] / system / "targets.npz",
                 allow_pickle=False) as bank:
        projector = bank["projectors"][seed + 1 if variant == "projector_random" else 0]
    q, z = norm["q"], norm["z"]
    x = ((q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
    y = ((z - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
    train_ids = norm["train"].astype(int)
    val_ids = norm["val"].astype(int)
    if np.intersect1d(train_ids, val_ids).size:
        raise ValueError("V111 train and validation overlap")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = CalibratedGANR(q.shape[1], y.shape[1], projector, activation,
                           adapter_scale=prior_cfg["stage_b"]["adapter_scale"],
                           allocation_temperature=1.0).to(device)
    prior_payload = torch.load(prior_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(prior_payload["state_dict"], strict=True)
    for module in (model.dominant_encoder, model.complement_encoder,
                   model.controller, model.rho_head, model.pi_head):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    model.log_allocation_temperature.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if sum(parameter.numel() for parameter in trainable) != prior_metric["stage_b_trainable_parameters"]:
        raise ValueError("V111 capacity differs from source")
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    xt = torch.as_tensor(x[train_ids], device=device)
    yt = torch.as_tensor(y[train_ids], device=device)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    probe_ids = val_ids[:cfg["validation_physics_count"]]
    probe_x = torch.as_tensor(x[probe_ids], device=device)
    started = time.perf_counter()
    candidates = []
    best_state, best_score, best_epoch = None, float("inf"), -1
    source_mse = float(prior_metric["validation_mse"])
    for epoch in range(cfg["finetune_epochs"] + 1):
        if epoch % cfg["validation_interval_epochs"] == 0:
            model.eval()
            with torch.no_grad():
                mse = float((model(xv) - yv).square().mean().cpu())
            residual = physical_residual(model, probe_x, q[probe_ids], norm, system)
            eligible = mse <= source_mse * cfg["validation_mse_tolerance_vs_source"] + 1e-12
            candidates.append({"epoch": epoch, "validation_mse": mse,
                               "validation_residual": residual,
                               "mse_eligible": eligible})
            if eligible and residual < best_score:
                best_score, best_epoch = residual, epoch
                best_state = {key: value.detach().cpu().clone()
                              for key, value in model.state_dict().items()}
        if epoch == cfg["finetune_epochs"]:
            break
        order = np.random.default_rng(seed * 1000003 + epoch + 700).permutation(len(train_ids))
        model.train()
        for start in range(0, len(order), cfg["batch_size"]):
            batch = order[start:start + cfg["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(xt[batch]) - yt[batch]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("V111 nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, cfg["gradient_clip_norm"])
            optimizer.step()
    if best_state is None:
        raise ValueError("V111 no validation checkpoint selected")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    with torch.no_grad():
        _, aux = model(probe_x, return_aux=True)
    uniform_deviation = float((aux["pi"] - .5).abs().max().cpu())
    if (variant == "allocation_uniform_exact" and
            uniform_deviation > prior_cfg["uniform_realized_allocation_tolerance"]):
        raise ValueError("V111 exact U allocation changed")
    folder.mkdir(parents=True)
    ckpt_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "variant": variant, "seed": seed,
                "protocol_id": cfg["protocol_id"]}, ckpt_path)
    report = {"status": "LRKZ_V111_MATCHED_VALIDATION_SELECTED_CHECKPOINT",
              "system": system, "activation": activation, "variant": variant,
              "seed": seed, "epochs_completed": cfg["finetune_epochs"],
              "selected_epoch": best_epoch, "validation_residual": best_score,
              "validation_mse": next(row["validation_mse"] for row in candidates
                                     if row["epoch"] == best_epoch),
              "source_validation_mse": source_mse,
              "uniform_max_abs_deviation": uniform_deviation,
              "stage_b_trainable_parameters": sum(p.numel() for p in trainable),
              "candidates": candidates, "training_wall_sec": time.perf_counter() - started,
              "test_inputs_or_labels_used_for_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "source_checkpoint": sha(prior_ckpt_path),
                                "source_metrics": sha(prior_metric_path),
                                "dataset": sha(dataset_path),
                                "code": sha(Path(__file__)),
                                "checkpoint": sha(ckpt_path)}}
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
                 args.config.resolve(), args.out.resolve(),
                 args.system, args.activation, args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "seed",
                       "selected_epoch", "validation_residual")}, indent=2))


if __name__ == "__main__":
    main()
