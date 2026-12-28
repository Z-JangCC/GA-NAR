"""Train three matched IEEE rho/pi controllers using expanded train-only geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.train_lrkz_v26_controller_pilot import heads, hellinger


VARIANTS = ["physics_true", "projector_random", "random_quantile_matched"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mapped_pi(raw: np.ndarray, random_train: np.ndarray,
              physical_train: np.ndarray) -> np.ndarray:
    random_quantiles = np.sort(random_train[:, 0])
    physical_quantiles = np.sort(physical_train[:, 0])
    if not np.all(np.diff(random_quantiles) > 0):
        raise ValueError("frozen train random pi quantiles contain ties")
    dominant = np.interp(raw[:, 0], random_quantiles, physical_quantiles)
    return np.stack((dominant, 1 - dominant), axis=1)


def train(root: Path, config_path: Path, output: Path,
          variant: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_EXPANDED_GEOMETRY_CONTROLLER_V43" or
            config["status"] != "LOCKED_BEFORE_V43_CONTROLLER_OUTCOMES" or
            config["variants"] != VARIANTS or config["seeds"] != [0, 1, 2] or
            config["activation"] != "relu" or config["adapter_scale"] != .1 or
            config["geometry_train_centers"] != 3072 or
            config["geometry_validation_centers"] != 256 or
            config["epochs"] != 300 or config["batch_size"] != 128 or
            config["patience"] != 50 or config["learning_rate"] != .001 or
            config["weight_decay"] != .0001 or
            config["prediction_backbone_trained"] or
            config["supervised_validation_or_test_used_for_training_or_selection"] or
            not config["future_external_descriptor_probe_required"] or
            config["end_to_end_claim_allowed"] or
            config["original_appendix_j_certified"] or
            variant not in VARIANTS or seed not in config["seeds"]):
        raise ValueError("V43 controller protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V43 controllers require explicit CUDA device")
    folder = output / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"V43 controller already exists: {folder}")
    old_path = root / config["old_targets"]
    new_path = root / config["new_targets"]
    old_quantile_path = root / config["old_quantile_targets"]
    old_verification_path = root / config["old_target_verification"]
    new_verification_path = root / config["new_target_verification"]
    old_verification = json.loads(old_verification_path.read_text())
    new_verification = json.loads(new_verification_path.read_text())
    if (old_verification["status"] != "PASS_LRKZ_V34_REVISED_GATE_IEEE_PHYSICAL_RANDOM_TARGETS" or
            old_verification["source_hashes"]["targets"] != sha(old_path) or
            new_verification["status"] != "PASS_LRKZ_V43_EXPANDED_TRAIN_ONLY_GEOMETRY_TARGETS" or
            new_verification["source_hashes"]["targets"] != sha(new_path)):
        raise ValueError("V43 controller target sources are not verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        train_ids, val_ids, test_ids = (data[key].astype(int) for key in ("train", "val", "test"))
        output_dim = data["z"].shape[1]
        q = data["q"]
    with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as new:
        old_indices, new_indices = old["center_indices"], new["center_indices"]
        old_rho, new_rho = old["rho"], new["rho"]
        old_pi, new_pi = old["pi"], new["pi"]
        old_projectors, new_projectors = old["projectors"], new["projectors"]
        if not np.array_equal(old_projectors, new_projectors):
            raise ValueError("V43 new target bank changed projector orientation")
    with np.load(old_quantile_path, allow_pickle=False) as old_quantile:
        old_matched = old_quantile["pi_matched"]
    index = seed + 1 if variant != "physics_true" else 0
    projector = old_projectors[index]
    if variant == "physics_true":
        train_pi = np.concatenate((old_pi[0], new_pi[0, :2048]))
        val_pi = new_pi[0, 2048:]
    elif variant == "projector_random":
        train_pi = np.concatenate((old_pi[index], new_pi[index, :2048]))
        val_pi = new_pi[index, 2048:]
    else:
        train_pi = np.concatenate((
            old_matched[seed],
            mapped_pi(new_pi[index, :2048], old_pi[index], old_pi[0])))
        val_pi = mapped_pi(new_pi[index, 2048:], old_pi[index], old_pi[0])
    train_indices = np.concatenate((old_indices, new_indices[:2048]))
    geometry_val_indices = new_indices[2048:]
    rho_train = np.concatenate((old_rho, new_rho[:2048]))
    rho_val = new_rho[2048:]
    if (len(train_indices) != 3072 or len(geometry_val_indices) != 256 or
            np.intersect1d(train_indices, geometry_val_indices).size or
            not np.isin(np.r_[train_indices, geometry_val_indices], train_ids).all() or
            np.intersect1d(np.r_[train_indices, geometry_val_indices], val_ids).size or
            np.intersect1d(np.r_[train_indices, geometry_val_indices], test_ids).size or
            not np.isfinite(train_pi).all() or
            not np.allclose(train_pi.sum(axis=1), 1, rtol=0, atol=1e-10)):
        raise ValueError("V43 controller geometry split or targets invalid")
    x_train = ((q[train_indices] - q_mean) / q_scale).astype(np.float32)
    x_val = ((q[geometry_val_indices] - q_mean) / q_scale).astype(np.float32)
    rho_baseline = float(np.mean((rho_train - rho_train.mean()) ** 2))
    pi_mean = train_pi.mean(axis=0)
    pi_baseline = float(.5 * np.mean(np.sum(
        (np.sqrt(train_pi) - np.sqrt(pi_mean)) ** 2, axis=1)))
    if rho_baseline <= 0 or pi_baseline <= 0:
        raise ValueError("V43 controller target variation is zero")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PaperFaithfulGANR(x_train.shape[1], output_dim, projector,
                              config["activation"], adapter_scale=config["adapter_scale"]).to(device)
    parameters = (list(model.dominant_encoder.parameters()) +
                  list(model.complement_encoder.parameters()) +
                  list(model.controller.parameters()) +
                  list(model.rho_head.parameters()) +
                  list(model.pi_head.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    xt = torch.as_tensor(x_train, device=device)
    rt = torch.as_tensor(rho_train, dtype=torch.float32, device=device)
    pt = torch.as_tensor(train_pi, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x_val, device=device)
    rv = torch.as_tensor(rho_val, dtype=torch.float32, device=device)
    pv = torch.as_tensor(val_pi, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(x_train))
        model.train()
        for start in range(0, len(order), config["batch_size"]):
            ids = order[start:start + config["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            predicted_rho, predicted_pi = heads(model, xt[ids])
            loss = ((predicted_rho - rt[ids]).square().mean() / rho_baseline +
                    hellinger(predicted_pi, pt[ids]) / pi_baseline)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite V43 controller loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predicted_rho, predicted_pi = heads(model, xv)
            val_loss = float(((predicted_rho - rv).square().mean() / rho_baseline +
                              hellinger(predicted_pi, pv) / pi_baseline).cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("V43 geometry validation selected no checkpoint")
    model.load_state_dict(best_state, strict=True)
    model = model.double().eval()
    with torch.no_grad():
        predicted_rho, predicted_pi = heads(model, torch.from_numpy(x_val).double().to(device))
    rho_hat, pi_hat = predicted_rho.cpu().numpy(), predicted_pi.cpu().numpy()
    rho_mse = float(np.mean((rho_hat - rho_val) ** 2))
    pi_h = float(.5 * np.mean(np.sum((np.sqrt(pi_hat) - np.sqrt(val_pi)) ** 2, axis=1)))
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    vectors = folder / "geometry_validation.npz"
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint)
    np.savez_compressed(vectors, center_indices=geometry_val_indices,
                        rho_prediction=rho_hat, pi_prediction=pi_hat,
                        rho_target=rho_val, pi_target=val_pi)
    report = {
        "status": "LRKZ_V43_CONTROLLER_GEOMETRY_VALIDATION_ONLY",
        "variant": variant, "seed": seed, "geometry_train_count": len(train_indices),
        "geometry_validation_count": len(geometry_val_indices),
        "best_epoch": best_epoch, "best_val_balanced_loss": best_val,
        "geometry_val_rho_mse": rho_mse,
        "geometry_val_rho_constant_mse": float(np.mean((rho_train.mean() - rho_val) ** 2)),
        "geometry_val_pi_hellinger": pi_h,
        "geometry_val_pi_constant_hellinger": float(.5 * np.mean(np.sum(
            (np.sqrt(pi_mean) - np.sqrt(val_pi)) ** 2, axis=1))),
        "geometry_val_pi_rmse": float(np.sqrt(np.mean((pi_hat - val_pi) ** 2))),
        "geometry_val_pi_constant_rmse": float(np.sqrt(np.mean((pi_mean - val_pi) ** 2))),
        "training_wall_sec": time.perf_counter() - started,
        "prediction_backbone_trained": False,
        "supervised_validation_or_test_used_for_selection": False,
        "external_confirmation_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "dataset": sha(dataset_path),
            "old_targets": sha(old_path), "new_targets": sha(new_path),
            "old_quantile_targets": sha(old_quantile_path),
            "old_target_verification": sha(old_verification_path),
            "new_target_verification": sha(new_verification_path),
            "training_code": sha(Path(__file__)),
            "model_code": sha(root / "rebuttal/model.py"),
            "checkpoint": sha(checkpoint), "vectors": sha(vectors),
        },
        "claim_boundary": "Controller-only balanced target supervision on expanded train geometry, selected by disjoint geometry validation. This does not train the prediction backbone, evaluate an external test, or certify submitted Appendix J.",
    }
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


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
