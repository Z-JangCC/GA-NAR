"""Train one rank-matched random IEEE arm with physical-marginal pi targets."""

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
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, config_path: Path, output: Path, activation: str,
        seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_QUANTILE_MATCHED_RANDOM_CONTROL_V40" or
            config["status"] != "LOCKED_BEFORE_V40_TARGET_CONSTRUCTION" or
            config["activations"] != ACTIVATIONS or config["seeds"] != [0, 1, 2] or
            config["variant"] != "random_quantile_matched" or
            config["training"] != BUDGET or config["expected_rank"] != 4 or
            activation not in ACTIVATIONS or seed not in config["seeds"] or
            config["test_used_for_target_construction_or_selection"] or
            not config["target_centers_train_only"] or
            not config["new_holdout_required_after_checkpoint_freeze"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V40 quantile control training protocol changed")
    reference_config_path = root / config["source_training_protocol"]
    reference_config = json.loads(reference_config_path.read_text())
    if reference_config["training"] != BUDGET:
        raise ValueError("V40 control training budget differs from V36")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V40 requires an explicit CUDA device")
    folder = output / activation / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"V40 run exists: {folder}")
    bank_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    bank_summary_path = bank_path.with_name("summary.json")
    bank_verification_path = root / "audits/lrkz_ieee_quantile_targets_v40_verification.json"
    bank_summary = json.loads(bank_summary_path.read_text())
    bank_verification = json.loads(bank_verification_path.read_text())
    if (bank_summary["status"] != "LRKZ_V40_IEEE_TRAIN_ONLY_QUANTILE_MATCHED_RANDOM_TARGETS" or
            bank_summary["source_hashes"]["targets"] != sha(bank_path) or
            bank_verification["status"] != "PASS_LRKZ_V40_TRAIN_ONLY_QUANTILE_RANDOM_TARGETS" or
            bank_verification["source_hashes"]["targets"] != sha(bank_path) or
            not bank_verification["physical_marginal_exactly_matched"] or
            bank_verification["test_data_used"]):
        raise ValueError("V40 train-only quantile targets not independently verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(bank_path, allow_pickle=False) as bank:
        indices, centers, rho = (bank[key] for key in
                                 ("center_indices", "centers", "rho"))
        pi_target = bank["pi_matched"][seed]
        projector = bank["projectors"][seed]
    if (len(indices) != 1024 or not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices]) or
            not np.isfinite(pi_target).all() or
            not np.allclose(pi_target.sum(axis=1), 1, rtol=0, atol=1e-10)):
        raise ValueError("V40 center or allocation target invalid")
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
    x_val_t = torch.as_tensor(x[val], device=device)
    y_val_t = torch.as_tensor(y_val, device=device)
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
            center_batch = center_order[
                np.arange(step * BUDGET["auxiliary_center_batch_size"],
                          (step + 1) * BUDGET["auxiliary_center_batch_size"]) % len(indices)]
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
                raise ValueError("nonfinite V40 training loss")
            loss.backward()
            if first_grad is None:
                first_grad = {name: float(torch.linalg.vector_norm(parameter.grad).detach().cpu())
                              if parameter.grad is not None else 0.0
                              for name, parameter in (("rho", model.rho_head.weight),
                                                      ("pi", model.pi_head.weight),
                                                      ("beta", model.beta_head.weight))}
                if any(not math.isfinite(value) or value <= 0 for value in first_grad.values()):
                    raise ValueError(f"inactive V40 controller: {first_grad}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), BUDGET["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(x_val_t) - y_val_t).square().mean().cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= BUDGET["patience"]:
            break
    if best_state is None:
        raise ValueError("V40 validation selected no checkpoint")
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": "ieee118_acpf",
                "activation": activation, "variant": config["variant"],
                "seed": seed, "protocol_id": config["protocol_id"]}, checkpoint_path)
    report = {
        "status": "LRKZ_V40_RANDOM_QUANTILE_MATCHED_ACTIVE_VALIDATION_ONLY",
        "protocol_id": config["protocol_id"], "activation": activation,
        "variant": config["variant"], "seed": seed,
        "train_count": len(train), "val_count": len(val),
        "geometry_center_count": len(indices),
        "best_epoch": best_epoch, "best_val_prediction_mse": best_val,
        "first_gradient_norms": first_grad,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_wall_sec": time.perf_counter() - started,
        "test_used_for_training_or_selection": False,
        "test_evaluation_started": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "reference_training_config": sha(reference_config_path),
                          "dataset": sha(dataset_path), "target_bank": sha(bank_path),
                          "target_summary": sha(bank_summary_path),
                          "target_verification": sha(bank_verification_path),
                          "model_code": sha(root / "rebuttal/model.py"),
                          "training_code": sha(Path(__file__)),
                          "checkpoint": sha(checkpoint_path)},
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--activation", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.root.resolve(), args.config.resolve(), args.out.resolve(),
                 args.activation, args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("status", "activation", "seed", "best_val_prediction_mse")}, indent=2))


if __name__ == "__main__":
    main()
