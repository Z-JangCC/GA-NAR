"""Train active GANR with expanded train-only physical target supervision."""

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


CONTROLLER_PREFIXES = ("dominant_encoder.", "complement_encoder.",
                       "controller.", "rho_head.", "pi_head.")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_V28_EXPANDED_GEOMETRY_END_TO_END_PHYSICS_PILOT" or
            config["status"] != "LOCKED_BEFORE_V28_TRAINING" or
            activation not in config["systems"].get(system, ()) or
            seed not in config["seeds"] or config["seeds"] != [0, 1, 2] or
            config["variant"] != "physics_true_only_development" or
            config["epoch_max"] != 400 or config["patience"] != 50 or
            config["batch_size"] != 256 or config["auxiliary_center_batch_size"] != 64 or
            config["lambda_rho"] != .5 or config["lambda_pi"] != .5 or
            config["adapter_scale"] != .01 or
            not config["must_use_fresh_holdout_after_model_freeze"] or
            config["test_used_for_selection_or_training"] or
            config["appendix_j_certified"] or config["causal_attribution_claim_allowed"]):
        raise ValueError("V28 end-to-end pilot protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V28 pilot requires an explicit CUDA device")
    folder = output / system / activation / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"V28 job exists: {folder}")
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store"
    dataset_path = release / "processed" / system / "dataset.npz"
    old_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
    new_path = root / "rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26" / system / "targets.npz"
    pretrain_folder = root / "rebuttal_runs/LRKZ_V26_CONTROLLER_PILOT" / system / str(seed)
    pretrain_checkpoint = pretrain_folder / "checkpoint.pt"
    pretrain_metrics_path = pretrain_folder / "metrics.json"
    pretrain_metrics = json.loads(pretrain_metrics_path.read_text())
    if (pretrain_metrics["status"] != "LRKZ_V26_CONTROLLER_TRAIN_VALIDATION_ONLY" or
            pretrain_metrics["source_hashes"]["checkpoint"] != sha(pretrain_checkpoint) or
            pretrain_metrics["external_test_used_for_training_or_selection"] or
            pretrain_metrics["prediction_backbone_trained"]):
        raise ValueError("V26 controller initialization is not verified")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        x_train = ((data["q"][train] - q_mean) / q_scale).astype(np.float32)
        y_train = ((data["z"][train] - z_mean) / z_scale).astype(np.float32)
        x_val = ((data["q"][val] - q_mean) / q_scale).astype(np.float32)
        y_val = ((data["z"][val] - z_mean) / z_scale).astype(np.float32)
        q_train = data["q"][train]
    with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as new:
        projector = old["projectors"][0]
        old_centers, old_rho, old_pi = old["centers"], old["rho"], old["pi"][0]
        new_centers, new_rho, new_pi = new["centers"], new["rho"], new["pi"]
        if not np.array_equal(projector, new["projector"]):
            raise ValueError("V28 expanded geometry projector differs")
        if (not np.isin(new["center_indices"], train).all() or
                np.intersect1d(new["center_indices"], val).size or
                np.intersect1d(new["center_indices"], test).size):
            raise ValueError("V28 geometry target indices leak outside train")
    centers = np.concatenate((old_centers, new_centers[:1792]))
    rho = np.concatenate((old_rho, new_rho[:1792]))
    pi = np.concatenate((old_pi, new_pi[:1792]))
    if (len(centers) != 2304 or len(new_centers[1792:]) != 256 or
            not np.isfinite(rho).all() or not np.allclose(pi.sum(axis=1), 1, atol=1e-10)):
        raise ValueError("V28 geometry target counts or simplex invalid")
    train_rows = {row.tobytes() for row in np.ascontiguousarray(q_train)}
    if any(row.tobytes() not in train_rows for row in np.ascontiguousarray(centers)):
        raise ValueError("V28 geometry center is not a supervised train input")
    x_center = ((centers - q_mean) / q_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PaperFaithfulGANR(x_train.shape[1], y_train.shape[1], projector,
                              activation, adapter_scale=config["adapter_scale"])
    pretrained = torch.load(pretrain_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    state = model.state_dict()
    loaded = []
    for name in state:
        if name.startswith(CONTROLLER_PREFIXES):
            state[name] = pretrained[name]
            loaded.append(name)
    if len(loaded) < 10:
        raise ValueError("V28 controller transfer loaded too few tensors")
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    x_center_t = torch.from_numpy(x_center).to(device)
    rho_t = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    first_grad = None
    started = time.perf_counter()
    for epoch in range(config["epoch_max"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        model.train()
        for step, start in enumerate(range(0, len(order), config["batch_size"])):
            batch = order[start:start + config["batch_size"]]
            center_batch = center_order[
                np.arange(step * config["auxiliary_center_batch_size"],
                          (step + 1) * config["auxiliary_center_batch_size"]) % len(center_order)]
            xb = torch.from_numpy(x_train[batch]).to(device)
            yb = torch.from_numpy(y_train[batch]).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            _, aux = model(x_center_t[center_batch], return_aux=True)
            prediction_loss = (prediction - yb).square().mean()
            rho_loss = (aux["rho"] - rho_t[center_batch]).square().mean()
            pi_loss = .5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                            torch.sqrt(pi_t[center_batch])).square().sum(dim=-1).mean()
            loss = prediction_loss + config["lambda_rho"] * rho_loss + config["lambda_pi"] * pi_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite V28 training loss")
            loss.backward()
            if first_grad is None:
                first_grad = {name: float(torch.linalg.vector_norm(parameter.grad).detach().cpu())
                              if parameter.grad is not None else 0.0
                              for name, parameter in (("rho", model.rho_head.weight),
                                                      ("pi", model.pi_head.weight),
                                                      ("beta", model.beta_head.weight))}
                if any(not math.isfinite(value) or value <= 0 for value in first_grad.values()):
                    raise ValueError("V28 controller path inactive")
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = float((model(x_val_t) - y_val_t).square().mean().cpu())
        if val_mse < best_val:
            best_val, best_epoch = val_mse, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("V28 validation selected no checkpoint")
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "activation": activation,
                "seed": seed, "protocol_id": config["protocol_id"]}, checkpoint)
    report = {"status": "LRKZ_V28_END_TO_END_PHYSICS_PILOT_TRAIN_VALIDATION_ONLY",
              "system": system, "activation": activation, "seed": seed,
              "supervised_train_count": len(train), "supervised_val_count": len(val),
              "geometry_train_count": len(centers),
              "geometry_validation_excluded_count": 256,
              "controller_tensors_transferred": loaded,
              "best_epoch": best_epoch, "best_val_prediction_mse": best_val,
              "first_gradient_norms": first_grad,
              "training_wall_sec": time.perf_counter() - started,
              "test_used_for_selection_or_training": False,
              "appendix_j_certified": False,
              "causal_attribution_claim_allowed": False,
              "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "old_targets": sha(old_path), "new_targets": sha(new_path),
                                "controller_checkpoint": sha(pretrain_checkpoint),
                                "controller_metrics": sha(pretrain_metrics_path),
                                "checkpoint": sha(checkpoint),
                                "model_code": sha(root / "rebuttal/model.py"),
                                "training_code": sha(Path(__file__))},
              "claim_boundary": "Physics-only development pilot with expanded train-side targets and pretrained active rho/pi heads. Checkpoint selection uses original validation prediction MSE; no test prediction is computed. Matched nonphysical controls and a fresh independent holdout are still required for causal or paper-faithful claims."}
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
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    report = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                 args.out.resolve(), args.system, args.activation, args.seed, args.device)
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "activation", "seed", "best_val_prediction_mse")}, indent=2))


if __name__ == "__main__":
    main()
