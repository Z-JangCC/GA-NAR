"""Test whether pi-only controller selection resolves V43 descriptor fit."""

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
from rebuttal.train_lrkz_ieee_expanded_controller_v43 import mapped_pi
from rebuttal.train_lrkz_v26_controller_pilot import heads, hellinger


VARIANTS = ["physics_true", "projector_random", "random_quantile_matched"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def train(root: Path, config_path: Path, output: Path,
          variant: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    source_config_path = root / config["source_controller_protocol"]
    source_config = json.loads(source_config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_EXPANDED_PI_ONLY_CONTROLLER_V44" or
            config["status"] != "LOCKED_BEFORE_V44_CONTROLLER_TRAINING" or
            config["variants"] != VARIANTS or config["seeds"] != [0, 1, 2] or
            config["geometry_train_centers"] != 3072 or
            config["geometry_validation_centers"] != 256 or
            config["activation"] != "relu" or config["adapter_scale"] != .1 or
            config["epochs"] != 300 or config["batch_size"] != 128 or
            config["patience"] != 50 or config["learning_rate"] != .001 or
            config["weight_decay"] != .0001 or
            source_config["geometry_train_centers"] != config["geometry_train_centers"] or
            source_config["geometry_validation_centers"] != config["geometry_validation_centers"] or
            source_config["variants"] != VARIANTS or
            config["prediction_backbone_trained"] or
            config["supervised_validation_or_test_used_for_training_or_selection"] or
            not config["future_external_descriptor_probe_required"] or
            config["end_to_end_claim_allowed"] or
            config["original_appendix_j_certified"] or
            variant not in VARIANTS or seed not in config["seeds"]):
        raise ValueError("V44 pi-only controller protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V44 pi-only controllers require CUDA")
    folder = output / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"V44 controller already exists: {folder}")
    verification_path = root / config["new_target_verification"]
    verification = json.loads(verification_path.read_text())
    old_path, new_path = root / config["old_targets"], root / config["new_targets"]
    old_quantile_path = root / config["old_quantile_targets"]
    if (verification["status"] != "PASS_LRKZ_V43_EXPANDED_TRAIN_ONLY_GEOMETRY_TARGETS" or
            verification["source_hashes"]["targets"] != sha(new_path)):
        raise ValueError("V44 expanded geometry targets not independently verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
        train_ids, val_ids, test_ids = (data[key].astype(int) for key in ("train", "val", "test"))
        output_dim = data["z"].shape[1]
    with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as new:
        old_indices, new_indices = old["center_indices"], new["center_indices"]
        old_pi, new_pi = old["pi"], new["pi"]
        if not np.array_equal(old["projectors"], new["projectors"]):
            raise ValueError("V44 geometry projector changed")
        projector = old["projectors"][seed + 1 if variant != "physics_true" else 0]
    with np.load(old_quantile_path, allow_pickle=False) as old_quantile:
        old_matched = old_quantile["pi_matched"]
    if variant == "physics_true":
        pi_train = np.r_[old_pi[0], new_pi[0, :2048]]
        pi_val = new_pi[0, 2048:]
    elif variant == "projector_random":
        pi_train = np.r_[old_pi[seed + 1], new_pi[seed + 1, :2048]]
        pi_val = new_pi[seed + 1, 2048:]
    else:
        pi_train = np.r_[old_matched[seed],
                         mapped_pi(new_pi[seed + 1, :2048], old_pi[seed + 1], old_pi[0])]
        pi_val = mapped_pi(new_pi[seed + 1, 2048:], old_pi[seed + 1], old_pi[0])
    geometry_train_ids = np.r_[old_indices, new_indices[:2048]]
    geometry_val_ids = new_indices[2048:]
    if (len(geometry_train_ids) != 3072 or len(geometry_val_ids) != 256 or
            np.intersect1d(geometry_train_ids, geometry_val_ids).size or
            not np.isin(np.r_[geometry_train_ids, geometry_val_ids], train_ids).all() or
            np.intersect1d(np.r_[geometry_train_ids, geometry_val_ids], val_ids).size or
            np.intersect1d(np.r_[geometry_train_ids, geometry_val_ids], test_ids).size or
            not np.isfinite(pi_train).all() or
            not np.allclose(pi_train.sum(axis=1), 1, rtol=0, atol=1e-10)):
        raise ValueError("V44 geometry split or pi target invalid")
    x_train = ((q[geometry_train_ids] - q_mean) / q_scale).astype(np.float32)
    x_val = ((q[geometry_val_ids] - q_mean) / q_scale).astype(np.float32)
    pi_mean = pi_train.mean(axis=0)
    pi_train_baseline = float(.5 * np.mean(np.sum(
        (np.sqrt(pi_train) - np.sqrt(pi_mean)) ** 2, axis=1)))
    if pi_train_baseline <= 0:
        raise ValueError("V44 pi target has no train variation")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PaperFaithfulGANR(x_train.shape[1], output_dim, projector, "relu",
                              adapter_scale=config["adapter_scale"]).to(device)
    parameters = (list(model.dominant_encoder.parameters()) +
                  list(model.complement_encoder.parameters()) +
                  list(model.controller.parameters()) +
                  list(model.pi_head.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    xt = torch.as_tensor(x_train, device=device)
    pt = torch.as_tensor(pi_train, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x_val, device=device)
    pv = torch.as_tensor(pi_val, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(x_train))
        model.train()
        for start in range(0, len(order), config["batch_size"]):
            ids = order[start:start + config["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            _, predicted_pi = heads(model, xt[ids])
            loss = hellinger(predicted_pi, pt[ids]) / pi_train_baseline
            if not torch.isfinite(loss):
                raise ValueError("nonfinite V44 pi-only loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            _, predicted_pi = heads(model, xv)
            val_loss = float((hellinger(predicted_pi, pv) / pi_train_baseline).cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("V44 geometry validation selected no checkpoint")
    model.load_state_dict(best_state, strict=True)
    model = model.double().eval()
    with torch.no_grad():
        _, predicted_pi = heads(model, torch.from_numpy(x_val).double().to(device))
    pi_hat = predicted_pi.cpu().numpy()
    val_pi_hellinger = float(.5 * np.mean(np.sum(
        (np.sqrt(pi_hat) - np.sqrt(pi_val)) ** 2, axis=1)))
    constant_hellinger = float(.5 * np.mean(np.sum(
        (np.sqrt(pi_mean) - np.sqrt(pi_val)) ** 2, axis=1)))
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    vectors = folder / "geometry_validation.npz"
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint)
    np.savez_compressed(vectors, center_indices=geometry_val_ids,
                        pi_prediction=pi_hat, pi_target=pi_val)
    result = {
        "status": "LRKZ_V44_PI_ONLY_GEOMETRY_VALIDATION_CONTROLLER",
        "variant": variant, "seed": seed,
        "geometry_train_count": len(geometry_train_ids),
        "geometry_validation_count": len(geometry_val_ids),
        "best_epoch": best_epoch, "best_val_pi_hellinger_over_train_constant": best_val,
        "geometry_val_pi_hellinger": val_pi_hellinger,
        "geometry_val_pi_constant_hellinger": constant_hellinger,
        "geometry_val_pi_rmse": float(np.sqrt(np.mean((pi_hat - pi_val) ** 2))),
        "geometry_val_pi_constant_rmse": float(np.sqrt(np.mean((pi_mean - pi_val) ** 2))),
        "training_wall_sec": time.perf_counter() - started,
        "prediction_backbone_trained": False,
        "supervised_validation_or_test_used_for_selection": False,
        "external_confirmation_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "source_config": sha(source_config_path),
            "dataset": sha(dataset_path), "old_targets": sha(old_path),
            "new_targets": sha(new_path), "old_quantile_targets": sha(old_quantile_path),
            "target_verification": sha(verification_path),
            "training_code": sha(Path(__file__)),
            "model_code": sha(root / "rebuttal/model.py"),
            "checkpoint": sha(checkpoint), "vectors": sha(vectors),
        },
        "claim_boundary": "Pi-only controller diagnostic on expanded train-only geometry, selected by separate geometry validation. No prediction backbone, external test, or submitted gate is certified.",
    }
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = train(args.root.resolve(), args.config.resolve(), args.out.resolve(),
                   args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in (
        "status", "variant", "seed", "best_epoch", "geometry_val_pi_hellinger")}, indent=2))


if __name__ == "__main__":
    main()
