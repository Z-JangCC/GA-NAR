"""Train one V65 active-GANR candidate with validation-only selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_nonphysical_v63 import pseudo_targets


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_paths(workspace: Path, root: Path, config: dict, system: str):
    dataset = (root / config["ieee_dataset"] if system == "ieee118_acpf" else
               workspace / config["source_release"] / "data_store/processed" /
               system / "dataset.npz")
    targets = root / config["target_banks"][system]
    verification = root / config["target_verifications"][system]
    return dataset, targets, verification


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, variant: str, candidate: str,
        seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_FIVE_ARM_EQUAL_VALIDATION_SEARCH_V65" or
            config["status"] != "LOCKED_BEFORE_V65_TRAINING_AND_V66_HOLDOUT_OUTCOMES" or
            activation not in config["systems"].get(system, ()) or
            variant not in config["variants"] or candidate not in ("A", "B") or
            seed not in config["seeds"] or config["seeds"] != [0, 1, 2] or
            config["candidate_selection_seed"] != 0 or
            config["final_confirmation_seeds"] != [1, 2] or
            config["candidate_grid"][candidate]["epochs"] != 400 or
            config["candidate_grid"][candidate]["patience"] != 400 or
            not config["train_centers_only"] or
            config["test_or_holdout_used_for_training_or_selection"] or
            not config["new_holdout_after_all_checkpoints_freeze"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V65 equal search protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V65 requires an explicit CUDA device")
    if seed != 0:
        selection_path = output / "selection_summary.json"
        selection = json.loads(selection_path.read_text())
        key = f"{system}/{activation}/{variant}"
        if (selection["status"] != "LRKZ_V65_VALIDATION_ONLY_CANDIDATES_SELECTED" or
                selection["source_hashes"]["config"] != sha(config_path) or
                selection["selected_candidates"][key] != candidate or
                selection["test_or_holdout_used_for_selection"]):
            raise ValueError("V65 final seeds require locked seed-0 selection")
    folder = output / system / activation / variant / candidate / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    dataset_path, target_path, verification_path = source_paths(
        workspace, root, config, system)
    verified = json.loads(verification_path.read_text())
    if (verified["source_hashes"]["targets"] != sha(target_path) or
            verified["original_appendix_j_certified"] or
            verified["rank"] != config["rank_by_system"][system]):
        raise ValueError("V65 train-only revised target bank not verified")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(target_path, allow_pickle=False) as bank:
        indices = bank["center_indices"].astype(int)
        centers, rho_physical, pi_bank, projectors = (
            bank[key] for key in ("centers", "rho", "pi", "projectors"))
    rank = config["rank_by_system"][system]
    if (not np.isin(indices, train).all() or len(np.unique(indices)) != len(indices) or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices]) or
            projectors.shape != (4, q.shape[1], q.shape[1]) or
            any(abs(float(np.trace(projector)) - rank) > 1e-8 for projector in projectors)):
        raise ValueError("V65 train-center split or rank-matched projector invalid")
    random_projector = variant in ("projector_random", "random_input_conditioning",
                                   "random_uniform_no_physics")
    projector_index = seed + 1 if random_projector else 0
    projector = projectors[projector_index]
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    if variant == "random_input_conditioning":
        rho, pi = pseudo_targets(x[indices].astype(np.float64), seed)
    elif variant == "random_uniform_no_physics":
        rho, pi = np.full(len(indices), .5), np.full((len(indices), 2), .5)
    else:
        rho = rho_physical
        pi = (np.full((len(indices), 2), .5) if variant == "allocation_uniform"
              else pi_bank[projector_index])
    if (rho.shape != (len(indices),) or pi.shape != (len(indices), 2) or
            not np.isfinite(rho).all() or not np.isfinite(pi).all() or
            not np.allclose(pi.sum(axis=1), 1, atol=1e-10)):
        raise ValueError("V65 target shape or value invalid")
    budget = config["candidate_grid"][candidate]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PaperFaithfulGANR(q.shape[1], z.shape[1], projector, activation,
                              adapter_scale=budget["adapter_scale"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=budget["learning_rate"],
                                  weight_decay=budget["weight_decay"])
    x_val = torch.as_tensor(x[val], device=device)
    y_val = torch.as_tensor(y[val], device=device)
    x_center = torch.as_tensor(x[indices], device=device)
    rho_center = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    first_grad = None
    started = time.perf_counter()
    for epoch in range(budget["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(indices))
        model.train()
        for step, start in enumerate(range(0, len(order), budget["batch_size"])):
            batch = train[order[start:start + budget["batch_size"]]]
            center_batch = center_order[
                np.arange(step * budget["auxiliary_center_batch_size"],
                          (step + 1) * budget["auxiliary_center_batch_size"]) % len(indices)]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(torch.as_tensor(x[batch], device=device))
            _, aux = model(x_center[center_batch], return_aux=True)
            prediction_loss = (prediction - torch.as_tensor(y[batch], device=device)).square().mean()
            rho_loss = (aux["rho"] - rho_center[center_batch]).square().mean()
            pi_loss = .5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                            torch.sqrt(pi_center[center_batch].clamp_min(0))).square().sum(dim=-1).mean()
            loss = prediction_loss + budget["rho_loss_weight"] * rho_loss + budget["pi_loss_weight"] * pi_loss
            if not torch.isfinite(loss):
                raise ValueError("V65 nonfinite training loss")
            loss.backward()
            if first_grad is None:
                first_grad = {name: float(torch.linalg.vector_norm(parameter.grad).detach().cpu())
                              if parameter.grad is not None else 0.0
                              for name, parameter in (("rho", model.rho_head.weight),
                                                      ("pi", model.pi_head.weight),
                                                      ("beta", model.beta_head.weight))}
                if any(not math.isfinite(value) or value <= 0 for value in first_grad.values()):
                    raise ValueError(f"V65 inactive control head: {first_grad}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), budget["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(x_val) - y_val).square().mean().cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("V65 validation selected no checkpoint")
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system,
                "activation": activation, "variant": variant,
                "candidate": candidate, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint_path)
    report = {
        "status": "LRKZ_V65_EQUAL_SEARCH_VALIDATION_ONLY_CHECKPOINT",
        "system": system, "activation": activation, "variant": variant,
        "candidate": candidate, "seed": seed,
        "train_count": len(train), "val_count": len(val),
        "geometry_center_count": len(indices),
        "best_epoch": best_epoch, "best_val_prediction_mse": best_val,
        "epochs_completed": budget["epochs"],
        "first_gradient_norms": first_grad,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "training_wall_sec": time.perf_counter() - started,
        "test_or_holdout_used_for_training_or_selection": False,
        "revised_source_numeric_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "targets": sha(target_path), "target_verification": sha(verification_path),
                          "model_code": sha(root / "rebuttal/model.py"),
                          "training_code": sha(Path(__file__)),
                          "checkpoint": sha(checkpoint_path)},
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--activation", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                 args.out.resolve(), args.system, args.activation,
                 args.variant, args.candidate, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "candidate", "seed",
                       "best_val_prediction_mse")}, indent=2))


if __name__ == "__main__":
    main()
