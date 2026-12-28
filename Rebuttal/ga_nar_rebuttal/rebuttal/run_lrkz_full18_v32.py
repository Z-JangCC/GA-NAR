"""Train a validation-selected active GANR checkpoint without test evaluation."""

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
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


SYSTEMS = {
    "ieee118_acpf": ["relu", "gelu", "silu", "mish", "softplus", "swiglu"],
    "kuramoto64": ["relu", "gelu", "silu", "mish", "softplus", "swiglu"],
    "nonlinear_heat_fem": ["relu", "gelu", "silu", "mish", "softplus", "swiglu"],
}
VARIANTS = ["physics_true", "projector_random", "allocation_uniform"]
BUDGET = {
    "epochs": 400, "batch_size": 256, "auxiliary_center_batch_size": 64,
    "patience": 50, "learning_rate": .001, "weight_decay": .00001,
    "gradient_clip_norm": 1.0, "adapter_scale": .01,
    "rho_loss_weight": .01, "pi_loss_weight": .0001,
    "checkpoint_selection": "minimum validation prediction MSE only",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, variant: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_FULL18_ACTIVE_GEOMETRY_V32" or
            config["status"] != "LOCKED_BEFORE_V32_TRAINING" or
            config["systems"] != SYSTEMS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["training"] != BUDGET or
            config["test_used_for_selection"] or not config["geometry_centers_train_only"] or
            not config["new_holdout_required_after_checkpoint_freeze"] or
            config["appendix_j_certified"] or config["paper_faithful_submitted_claim"] or
            activation not in config["systems"].get(system, ()) or
            variant not in VARIANTS or seed not in config["seeds"]):
        raise ValueError("V32 full-18 training protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V32 requires an explicit CUDA device")
    run_dir = output / system / activation / variant / str(seed)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"V32 run already exists: {run_dir}")

    arrays, dataset_path, centers, center_ids, rho_target, pi_target, projector, sources = load_assets(
        workspace, root, config, system, variant, seed)
    train, val = (arrays[key].astype(int) for key in ("train", "val"))
    x = ((arrays["q"] - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
    y_train = ((arrays["z"][train] - arrays["z_mean"]) / arrays["z_scale"]).astype(np.float32)
    y_val = ((arrays["z"][val] - arrays["z_mean"]) / arrays["z_scale"]).astype(np.float32)
    train_pos = {int(index): pos for pos, index in enumerate(train)}
    if any(int(index) not in train_pos for index in center_ids):
        raise ValueError("a geometry center is outside train")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PaperFaithfulGANR(x.shape[1], arrays["z"].shape[1], projector,
                              activation, adapter_scale=BUDGET["adapter_scale"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BUDGET["learning_rate"],
                                  weight_decay=BUDGET["weight_decay"])
    x_val = torch.as_tensor(x[val], device=device)
    y_val_t = torch.as_tensor(y_val, device=device)
    x_center = torch.as_tensor(x[center_ids], device=device)
    rho_center = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    first_grad = None
    started = time.perf_counter()
    for epoch in range(BUDGET["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(center_ids))
        model.train()
        for step, start in enumerate(range(0, len(order), BUDGET["batch_size"])):
            batch_pos = order[start:start + BUDGET["batch_size"]]
            batch_ids = train[batch_pos]
            center_batch = center_order[
                np.arange(step * BUDGET["auxiliary_center_batch_size"],
                          (step + 1) * BUDGET["auxiliary_center_batch_size"]) % len(center_ids)]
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
                raise ValueError("nonfinite V32 training loss")
            loss.backward()
            if first_grad is None:
                first_grad = {name: float(torch.linalg.vector_norm(parameter.grad).detach().cpu())
                              if parameter.grad is not None else 0.0
                              for name, parameter in (("rho", model.rho_head.weight),
                                                      ("pi", model.pi_head.weight),
                                                      ("beta", model.beta_head.weight))}
                if any(not math.isfinite(value) or value <= 0 for value in first_grad.values()):
                    raise ValueError(f"inactive V32 control head: {first_grad}")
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
        raise ValueError("V32 validation selected no checkpoint")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    torch.save({"state_dict": best_state, "seed": seed, "system": system,
                "activation": activation, "variant": variant,
                "protocol_id": config["protocol_id"]}, checkpoint)
    report = {
        "status": "V32_ACTIVE_GANR_FULL18_VALIDATION_ONLY_GATE_UNCERTIFIED",
        "protocol_id": config["protocol_id"], "system": system,
        "activation": activation, "variant": variant, "seed": seed,
        "train_count": len(train), "val_count": len(val),
        "geometry_center_count": len(center_ids),
        "best_epoch": best_epoch, "best_val_prediction_mse": best_val,
        "first_gradient_norms": first_grad,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_wall_sec": time.perf_counter() - started,
        "test_used_for_selection_or_training": False,
        "test_evaluation_started": False,
        "appendix_j_certified": False,
        "paper_faithful_submitted_claim": False,
        "source_hashes": {"protocol": sha(config_path), "dataset": sha(dataset_path),
                          "model_code": sha(root / "rebuttal/model.py"),
                          "asset_loader_code": sha(root / "rebuttal/run_lrkz_h7_revised_v23.py"),
                          "training_code": sha(Path(__file__)),
                          "checkpoint": sha(checkpoint), **sources},
    }
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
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
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                 args.out.resolve(), args.system, args.activation, args.variant,
                 args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "activation", "variant", "seed", "best_val_prediction_mse")}, indent=2))


if __name__ == "__main__":
    main()
