"""Train matched pi-only controllers on 11,264 IEEE train geometry centers."""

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
    if (config["protocol_id"] != "LRKZ_IEEE_LARGE_BUDGET_PI_ONLY_CONTROLLER_V46" or
            config["status"] != "LOCKED_BEFORE_V46_CONTROLLER_TRAINING" or
            config["variants"] != VARIANTS or config["seeds"] != [0, 1, 2] or
            config["geometry_train_centers"] != 11264 or
            config["geometry_validation_centers"] != 256 or
            config["activation"] != "relu" or config["adapter_scale"] != .1 or
            config["epochs"] != 300 or config["batch_size"] != 128 or
            config["patience"] != 50 or config["learning_rate"] != .001 or
            config["weight_decay"] != .0001 or
            source_config["variants"] != VARIANTS or
            source_config["epochs"] != config["epochs"] or
            source_config["batch_size"] != config["batch_size"] or
            source_config["patience"] != config["patience"] or
            source_config["learning_rate"] != config["learning_rate"] or
            source_config["weight_decay"] != config["weight_decay"] or
            config["prediction_backbone_trained"] or
            config["supervised_validation_or_test_used_for_training_or_selection"] or
            not config["future_external_descriptor_probe_required"] or
            config["end_to_end_claim_allowed"] or
            config["original_appendix_j_certified"] or
            variant not in VARIANTS or seed not in config["seeds"]):
        raise ValueError("V46 controller protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V46 pi controllers require explicit CUDA")
    folder = output / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"V46 pi controller exists: {folder}")
    target_verification_path = root / config["v46_target_verification"]
    target_verification = json.loads(target_verification_path.read_text())
    v46_path = root / config["v46_targets"]
    if (target_verification["status"] != "PASS_LRKZ_V46_11264_TRAIN_ONLY_GEOMETRY_BUDGET" or
            target_verification["source_hashes"]["targets"] != sha(v46_path)):
        raise ValueError("V46 large target bank not independently verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
        train_ids, val_ids, test_ids = (data[key].astype(int) for key in ("train", "val", "test"))
        output_dim = data["z"].shape[1]
    v34_path = root / config["v34_targets"]
    v40_path = root / config["v40_quantile_targets"]
    v43_path = root / config["v43_targets"]
    with np.load(v34_path, allow_pickle=False) as v34, np.load(v43_path, allow_pickle=False) as v43, np.load(v46_path, allow_pickle=False) as v46:
        old_ids, mid_ids, new_ids = (bank["center_indices"] for bank in (v34, v43, v46))
        old_pi, mid_pi, new_pi = (bank["pi"] for bank in (v34, v43, v46))
        old_projectors = v34["projectors"]
        if (not np.array_equal(old_projectors, v43["projectors"]) or
                not np.array_equal(old_projectors, v46["projectors"])):
            raise ValueError("V46 large controller projector bank changed")
    with np.load(v40_path, allow_pickle=False) as v40:
        old_matched = v40["pi_matched"]
    index = 0 if variant == "physics_true" else seed + 1
    projector = old_projectors[index]
    if variant == "physics_true":
        train_pi = np.r_[old_pi[0], mid_pi[0, :2048], new_pi[0, :8192]]
        val_pi = new_pi[0, 8192:]
    elif variant == "projector_random":
        train_pi = np.r_[old_pi[index], mid_pi[index, :2048], new_pi[index, :8192]]
        val_pi = new_pi[index, 8192:]
    else:
        train_pi = np.r_[
            old_matched[seed],
            mapped_pi(mid_pi[index, :2048], old_pi[index], old_pi[0]),
            mapped_pi(new_pi[index, :8192], old_pi[index], old_pi[0]),
        ]
        val_pi = mapped_pi(new_pi[index, 8192:], old_pi[index], old_pi[0])
    train_indices = np.r_[old_ids, mid_ids[:2048], new_ids[:8192]]
    geometry_val_indices = new_ids[8192:]
    if (len(train_indices) != 11264 or len(geometry_val_indices) != 256 or
            len(np.unique(train_indices)) != len(train_indices) or
            np.intersect1d(train_indices, geometry_val_indices).size or
            not np.isin(np.r_[train_indices, geometry_val_indices], train_ids).all() or
            np.intersect1d(np.r_[train_indices, geometry_val_indices], val_ids).size or
            np.intersect1d(np.r_[train_indices, geometry_val_indices], test_ids).size or
            not np.isfinite(train_pi).all() or
            not np.allclose(train_pi.sum(axis=1), 1, rtol=0, atol=1e-10)):
        raise ValueError("V46 controller target split invalid")
    x_train = ((q[train_indices] - q_mean) / q_scale).astype(np.float32)
    x_val = ((q[geometry_val_indices] - q_mean) / q_scale).astype(np.float32)
    pi_mean = train_pi.mean(axis=0)
    pi_baseline = float(.5 * np.mean(np.sum(
        (np.sqrt(train_pi) - np.sqrt(pi_mean)) ** 2, axis=1)))
    if pi_baseline <= 0:
        raise ValueError("V46 pi targets have no train variation")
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
    pt = torch.as_tensor(train_pi, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x_val, device=device)
    pv = torch.as_tensor(val_pi, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(x_train))
        model.train()
        for start in range(0, len(order), config["batch_size"]):
            ids = order[start:start + config["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            _, prediction = heads(model, xt[ids])
            loss = hellinger(prediction, pt[ids]) / pi_baseline
            if not torch.isfinite(loss):
                raise ValueError("nonfinite V46 pi controller loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            _, prediction = heads(model, xv)
            val_loss = float((hellinger(prediction, pv) / pi_baseline).cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("V46 geometry validation selected no checkpoint")
    model.load_state_dict(best_state, strict=True)
    model = model.double().eval()
    with torch.no_grad():
        _, prediction = heads(model, torch.from_numpy(x_val).double().to(device))
    pi_hat = prediction.cpu().numpy()
    pi_h = float(.5 * np.mean(np.sum((np.sqrt(pi_hat) - np.sqrt(val_pi)) ** 2, axis=1)))
    constant_h = float(.5 * np.mean(np.sum((np.sqrt(pi_mean) - np.sqrt(val_pi)) ** 2, axis=1)))
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    vectors = folder / "geometry_validation.npz"
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint)
    np.savez_compressed(vectors, center_indices=geometry_val_indices,
                        pi_prediction=pi_hat, pi_target=val_pi)
    result = {
        "status": "LRKZ_V46_LARGE_PI_CONTROLLER_GEOMETRY_VALIDATION_ONLY",
        "variant": variant, "seed": seed,
        "geometry_train_count": len(train_indices),
        "geometry_validation_count": len(geometry_val_indices),
        "best_epoch": best_epoch,
        "best_val_pi_hellinger_over_train_constant": best_val,
        "geometry_val_pi_hellinger": pi_h,
        "geometry_val_pi_constant_hellinger": constant_h,
        "geometry_val_pi_rmse": float(np.sqrt(np.mean((pi_hat - val_pi) ** 2))),
        "geometry_val_pi_constant_rmse": float(np.sqrt(np.mean((pi_mean - val_pi) ** 2))),
        "training_wall_sec": time.perf_counter() - started,
        "prediction_backbone_trained": False,
        "supervised_validation_or_test_used_for_selection": False,
        "external_confirmation_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "source_config": sha(source_config_path),
            "dataset": sha(dataset_path), "v34_targets": sha(v34_path),
            "v40_targets": sha(v40_path), "v43_targets": sha(v43_path),
            "v46_targets": sha(v46_path),
            "v46_target_verification": sha(target_verification_path),
            "model_code": sha(root / "rebuttal/model.py"),
            "training_code": sha(Path(__file__)),
            "checkpoint": sha(checkpoint), "vectors": sha(vectors),
        },
        "claim_boundary": "Pi-only controller diagnostic on 11264 train-side geometry targets. No supervised val/test input, prediction backbone training, independent geometry confirmation, or submitted Appendix J gate pass.",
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
