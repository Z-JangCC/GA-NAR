"""Train all matched Kuramoto controls with stronger active modulation."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.build_lrkz_kuramoto_revised_targets_v53 import sha
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_kuramoto_revised_v53 import ACTIVATIONS, VARIANTS


BUDGET = {
    "epochs": 400, "batch_size": 256, "auxiliary_center_batch_size": 64,
    "patience": 400, "learning_rate": .001, "weight_decay": 1e-5,
    "gradient_clip_norm": 1.0, "adapter_scale": .1,
    "rho_loss_weight": .01, "pi_loss_weight": .01,
    "checkpoint_selection": "minimum validation prediction MSE only",
}


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        activation: str, variant: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    fixed_epoch = config["protocol_id"] == "LRKZ_KURAMOTO_RANK1_FIXED_EPOCH_CONTROLS_V59"
    if (config["protocol_id"] not in ("LRKZ_KURAMOTO_RANK1_STRONGER_ACTIVE_CONTROLS_V55",
                                       "LRKZ_KURAMOTO_RANK1_FIXED_EPOCH_CONTROLS_V59") or
            config["status"] not in ("LOCKED_BEFORE_V55_TRAINING_OUTCOMES",
                                      "LOCKED_BEFORE_V59_FIXED_EPOCH_OUTCOMES") or
            config["system"] != "kuramoto64" or config["rank"] != 1 or
            config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or
            (config["training"] != BUDGET and not fixed_epoch) or
            activation not in ACTIVATIONS or variant not in VARIANTS or
            seed not in config["seeds"] or not config["train_centers_only"] or
            config["test_or_validation_targets_used_for_training_or_selection"] or
            not config["new_holdout_required_after_checkpoint_freeze"] or
            not config["revised_source_numeric_gate_pass"] or
            config["original_appendix_j_certified"] or
            (fixed_epoch and config["training"]["checkpoint_selection"] != "final epoch 400")):
        raise ValueError("V55 training protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V55 requires explicit CUDA device")
    folder = output / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"V55 run exists: {folder}")
    target_path = root / config["source_targets"]
    target_summary_path = target_path.with_name("summary.json")
    target_verify_path = root / "audits/lrkz_kuramoto_revised_targets_v53_verification.json"
    target_summary, target_verify = (json.loads(path.read_text()) for path in
                                     (target_summary_path, target_verify_path))
    if (target_summary["status"] != "LRKZ_V53_KURAMOTO_PASSED_REVISED_GATE_MATCHED_TARGETS" or
            target_summary["source_hashes"]["targets"] != sha(target_path) or
            target_verify["status"] != "PASS_LRKZ_V53_KURAMOTO_MATCHED_PASSED_GATE_TARGETS" or
            target_verify["source_hashes"]["targets"] != sha(target_path) or
            target_verify["original_appendix_j_certified"]):
        raise ValueError("V55 train-only source targets invalid")
    dataset_path = (workspace / config["source_release"] / "data_store/processed" /
                    "kuramoto64/dataset.npz")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(target_path, allow_pickle=False) as targets:
        indices, centers, rho = (targets[key] for key in
                                 ("center_indices", "centers", "rho"))
        pi_bank, projectors = targets["pi"], targets["projectors"]
    index = seed + 1 if variant == "projector_random" else 0
    projector = projectors[index]
    pi_target = (np.full((len(indices), 2), .5) if variant == "allocation_uniform"
                 else pi_bank[index])
    if (len(indices) != 512 or not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices]) or
            not np.isfinite(rho).all() or not np.isfinite(pi_target).all() or
            not np.allclose(pi_target.sum(-1), 1, rtol=0, atol=1e-10)):
        raise ValueError("V55 train-only target split invalid")
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y_train = ((z[train] - z_mean) / z_scale).astype(np.float32)
    y_val = ((z[val] - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PaperFaithfulGANR(63, 63, projector, activation,
                              adapter_scale=BUDGET["adapter_scale"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BUDGET["learning_rate"],
                                  weight_decay=BUDGET["weight_decay"])
    x_val = torch.as_tensor(x[val], device=device)
    y_val_tensor = torch.as_tensor(y_val, device=device)
    x_center = torch.as_tensor(x[indices], device=device)
    rho_center = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    first_grad = None
    started = time.perf_counter()
    for epoch in range(BUDGET["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(indices))
        model.train()
        for step, start in enumerate(range(0, len(order), BUDGET["batch_size"])):
            batch_pos = order[start:start + BUDGET["batch_size"]]
            batch_ids = train[batch_pos]
            center_ids = center_order[
                np.arange(step * BUDGET["auxiliary_center_batch_size"],
                          (step + 1) * BUDGET["auxiliary_center_batch_size"]) % len(indices)]
            optimizer.zero_grad(set_to_none=True)
            pred = model(torch.as_tensor(x[batch_ids], device=device))
            _, aux = model(x_center[center_ids], return_aux=True)
            pred_loss = (pred - torch.as_tensor(y_train[batch_pos], device=device)).square().mean()
            rho_loss = (aux["rho"] - rho_center[center_ids]).square().mean()
            pi_loss = .5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                            torch.sqrt(pi_center[center_ids].clamp_min(0))).square().sum(-1).mean()
            loss = pred_loss + BUDGET["rho_loss_weight"] * rho_loss + BUDGET["pi_loss_weight"] * pi_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite V55 training loss")
            loss.backward()
            if first_grad is None:
                first_grad = {name: float(torch.linalg.vector_norm(parameter.grad).detach().cpu())
                              if parameter.grad is not None else 0.0
                              for name, parameter in (("rho", model.rho_head.weight),
                                                      ("pi", model.pi_head.weight),
                                                      ("beta", model.beta_head.weight))}
                if any(not math.isfinite(value) or value <= 0 for value in first_grad.values()):
                    raise ValueError(f"inactive V55 control head: {first_grad}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), BUDGET["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(x_val) - y_val_tensor).square().mean().cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= BUDGET["patience"]:
            break
    if fixed_epoch:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        best_epoch = BUDGET["epochs"] - 1
    if best_state is None:
        raise ValueError("V55 validation selected no checkpoint")
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": "kuramoto64",
                "activation": activation, "variant": variant, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint_path)
    report = {
        "status": ("LRKZ_V59_KURAMOTO_FIXED_EPOCH_ACTIVE" if fixed_epoch else
                   "LRKZ_V55_KURAMOTO_STRONGER_ACTIVE_VALIDATION_ONLY"),
        "protocol_id": config["protocol_id"], "system": "kuramoto64",
        "activation": activation, "variant": variant, "seed": seed,
        "train_count": len(train), "val_count": len(val),
        "geometry_center_count": len(indices),
        "best_epoch": best_epoch, "best_val_prediction_mse": best_val,
        "first_gradient_norms": first_grad,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_wall_sec": time.perf_counter() - started,
        "test_used_for_training_or_selection": False,
        "test_evaluation_started": False,
        "revised_source_numeric_gate_pass": True,
        "original_appendix_j_certified": False,
        "paper_faithful_submitted_claim": False,
        "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "targets": sha(target_path), "target_summary": sha(target_summary_path),
                          "target_verification": sha(target_verify_path),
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
    parser.add_argument("--activation", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                 args.out.resolve(), args.activation, args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("status", "activation", "variant", "seed", "best_val_prediction_mse")},
                     indent=2))


if __name__ == "__main__":
    main()
