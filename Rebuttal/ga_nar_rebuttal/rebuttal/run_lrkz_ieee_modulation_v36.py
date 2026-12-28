"""Train one IEEE active-GANR arm at the preregistered 0.1 modulation scale."""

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
from rebuttal.run_lrkz_ieee_revised_v34 import ACTIVATIONS, VARIANTS, BUDGET as V34_BUDGET


BUDGET = {**V34_BUDGET, "adapter_scale": .1}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, config_path: Path, output: Path, activation: str,
        variant: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_REVISED_GATE_MODULATION_SCALE_V36" or
            config["status"] != "LOCKED_BEFORE_V36_TRAINING" or
            config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["training"] != BUDGET or
            config["expected_rank"] != 4 or config["center_count"] != 1024 or
            activation not in ACTIVATIONS or variant not in VARIANTS or seed not in config["seeds"] or
            config["test_used_for_selection"] or not config["target_centers_train_only"] or
            not config["new_holdout_required_after_checkpoint_freeze"] or
            not config["revised_source_gate_pass"] or config["original_appendix_j_certified"] or
            config["paper_faithful_submitted_claim"]):
        raise ValueError("V36 modulation-scale protocol changed")
    source_config_path = root / config["source_training_protocol"]
    source_config = json.loads(source_config_path.read_text())
    if source_config["training"] != V34_BUDGET:
        raise ValueError("V36 differs from V34 in more than declared adapter scale")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V36 requires explicit CUDA device")
    folder = output / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"V36 run exists: {folder}")
    target_path = root / config["source_targets"]
    target_summary_path = root / config["source_target_summary"]
    target_verification_path = root / config["source_target_verification"]
    gate_verification_path = root / config["source_gate_verification"]
    target_summary = json.loads(target_summary_path.read_text())
    target_verification = json.loads(target_verification_path.read_text())
    gate_verification = json.loads(gate_verification_path.read_text())
    if (target_summary["status"] != "LRKZ_V34_REVISED_GATE_IEEE_TRAIN_ONLY_TARGETS" or
            target_summary["source_hashes"]["targets"] != sha(target_path) or
            target_verification["status"] != "PASS_LRKZ_V34_REVISED_GATE_IEEE_PHYSICAL_RANDOM_TARGETS" or
            target_verification["source_hashes"]["targets"] != sha(target_path) or
            gate_verification["status"] != "PASS_V21_INDEPENDENT_PHYSICAL_GATE_REPLAY" or
            not gate_verification["numeric_gate_pass"] or
            gate_verification["original_appendix_j_certified"]):
        raise ValueError("V36 revised rank-4 source targets are not verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(target_path, allow_pickle=False) as targets:
        center_indices, centers, rho = (targets[key] for key in
                                         ("center_indices", "centers", "rho"))
        bank_pi, projectors = targets["pi"], targets["projectors"]
    target_index = seed + 1 if variant == "projector_random" else 0
    projector = projectors[target_index]
    pi_target = (np.full((len(center_indices), 2), .5)
                 if variant == "allocation_uniform" else bank_pi[target_index])
    if (len(center_indices) != config["center_count"] or
            not np.isin(center_indices, train).all() or
            np.intersect1d(center_indices, val).size or
            np.intersect1d(center_indices, test).size or
            not np.array_equal(centers, q[center_indices]) or
            not np.isfinite(rho).all() or not np.isfinite(pi_target).all() or
            not np.allclose(pi_target.sum(axis=-1), 1, atol=1e-10)):
        raise ValueError("V36 target rows or split invalid")
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y_train = ((z[train] - z_mean) / z_scale).astype(np.float32)
    y_val = ((z[val] - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PaperFaithfulGANR(x.shape[1], z.shape[1], projector,
                              activation, adapter_scale=BUDGET["adapter_scale"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BUDGET["learning_rate"],
                                  weight_decay=BUDGET["weight_decay"])
    x_val = torch.as_tensor(x[val], device=device)
    y_val_t = torch.as_tensor(y_val, device=device)
    x_center = torch.as_tensor(x[center_indices], device=device)
    rho_center = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    first_grad = None
    started = time.perf_counter()
    for epoch in range(BUDGET["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(center_indices))
        model.train()
        for step, start in enumerate(range(0, len(order), BUDGET["batch_size"])):
            batch_pos = order[start:start + BUDGET["batch_size"]]
            batch_ids = train[batch_pos]
            center_batch = center_order[
                np.arange(step * BUDGET["auxiliary_center_batch_size"],
                          (step + 1) * BUDGET["auxiliary_center_batch_size"]) % len(center_indices)]
            xb = torch.as_tensor(x[batch_ids], device=device)
            yb = torch.as_tensor(y_train[batch_pos], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            _, aux = model(x_center[center_batch], return_aux=True)
            prediction_loss = (prediction - yb).square().mean()
            rho_loss = (aux["rho"] - rho_center[center_batch]).square().mean()
            pi_loss = .5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                            torch.sqrt(pi_center[center_batch].clamp_min(0))).square().sum(dim=-1).mean()
            loss = prediction_loss + BUDGET["rho_loss_weight"] * rho_loss + BUDGET["pi_loss_weight"] * pi_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite V36 training loss")
            loss.backward()
            if first_grad is None:
                first_grad = {name: float(torch.linalg.vector_norm(parameter.grad).detach().cpu())
                              if parameter.grad is not None else 0.0
                              for name, parameter in (("rho", model.rho_head.weight),
                                                      ("pi", model.pi_head.weight),
                                                      ("beta", model.beta_head.weight))}
                if any(not math.isfinite(value) or value <= 0 for value in first_grad.values()):
                    raise ValueError(f"inactive V36 control head: {first_grad}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), BUDGET["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(x_val) - y_val_t).square().mean().cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= BUDGET["patience"]:
            break
    if best_state is None:
        raise ValueError("V36 validation selected no checkpoint")
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": "ieee118_acpf",
                "activation": activation, "variant": variant, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint)
    report = {
        "status": "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY",
        "protocol_id": config["protocol_id"], "system": "ieee118_acpf",
        "activation": activation, "variant": variant, "seed": seed,
        "train_count": len(train), "val_count": len(val),
        "geometry_center_count": len(center_indices),
        "best_epoch": best_epoch, "best_val_prediction_mse": best_val,
        "first_gradient_norms": first_grad,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_wall_sec": time.perf_counter() - started,
        "test_used_for_selection_or_training": False,
        "test_evaluation_started": False,
        "revised_source_gate_pass": True,
        "original_appendix_j_certified": False,
        "paper_faithful_submitted_claim": False,
        "source_hashes": {"protocol": sha(config_path), "source_training_protocol": sha(source_config_path),
                          "dataset": sha(dataset_path), "targets": sha(target_path),
                          "target_summary": sha(target_summary_path),
                          "target_verification": sha(target_verification_path),
                          "gate_verification": sha(gate_verification_path),
                          "model_code": sha(root / "rebuttal/model.py"),
                          "training_code": sha(Path(__file__)), "checkpoint": sha(checkpoint)},
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--activation", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.root.resolve(), args.config.resolve(), args.out.resolve(),
                 args.activation, args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("status", "activation", "variant", "seed", "best_val_prediction_mse")}, indent=2))


if __name__ == "__main__":
    main()
