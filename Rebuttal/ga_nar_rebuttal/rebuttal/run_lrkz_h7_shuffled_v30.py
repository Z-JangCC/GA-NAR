"""Train one active GANR job with jointly shuffled train-center rho/pi."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def shuffle_seed(protocol_id: str, system: str, seed: int) -> int:
    raw = f"{protocol_id}|{system}|{seed}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def load_assets(workspace: Path, root: Path, config: dict, system: str, variant: str, seed: int):
    if system == "ieee118_acpf":
        dataset_path = workspace / config["ieee_dataset"]
        true_path = workspace / config["ieee_physical_targets"]
        random_path = workspace / config["ieee_random_targets"]
        with np.load(true_path, allow_pickle=False) as true, np.load(random_path, allow_pickle=False) as random:
            indices, centers = true["center_indices"].astype(int), true["centers"]
            rho = true["rho"]
            pi = (true["pi"] if variant == "physics_true" else
                  random["pi"][seed] if variant == "projector_random" else
                  np.full((len(indices), 2), .5))
            projector = random["projectors"][seed] if variant == "projector_random" else true["projector"]
            if not np.array_equal(indices, random["center_indices"]):
                raise ValueError("IEEE random and physical geometry centers differ")
        sources = {"physical_targets": sha(true_path), "random_targets": sha(random_path)}
    else:
        dataset_path = workspace / config["source_release"] / "data_store/processed" / system / "dataset.npz"
        target_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        verification_path = target_path.with_name("summary.json")
        verification = json.loads(verification_path.read_text())
        if (verification["status"] != "LRKZ_H7_V21_REAL_EXACT_TRACE_TARGETS_EXPLORATORY" or
                verification["source_hashes"]["targets"] != sha(target_path) or
                verification["test_data_used"] or verification["appendix_j_certified"]):
            raise ValueError("P2/P3 exact-trace targets are not bound to their source")
        with np.load(target_path, allow_pickle=False) as target:
            centers, rho = target["centers"], target["rho"]
            pi = (target["pi"][0] if variant == "physics_true" else
                  target["pi"][seed + 1] if variant == "projector_random" else
                  np.full((len(centers), 2), .5))
            projector = target["projectors"][seed + 1] if variant == "projector_random" else target["projectors"][0]
        sources = {"targets": sha(target_path), "target_summary": sha(verification_path)}
        indices = None
    with np.load(dataset_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    train, val, test = (arrays[key].astype(int) for key in ("train", "val", "test"))
    if indices is None:
        train_map = {row.tobytes(): int(index) for index, row in zip(
            train, np.ascontiguousarray(arrays["q"][train]))}
        indices = np.asarray([train_map.get(row.tobytes(), -1) for row in np.ascontiguousarray(centers)])
    if (len(indices) != config["center_count"][system] or len(np.unique(indices)) != len(indices) or
            not np.isin(indices, train).all() or np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size or
            not np.array_equal(centers, arrays["q"][indices]) or
            rho.shape != (len(indices),) or pi.shape != (len(indices), 2) or
            not np.isfinite(rho).all() or not np.isfinite(pi).all() or
            not np.allclose(pi.sum(axis=1), 1, atol=1e-10)):
        raise ValueError("geometry targets are not valid train-only labels")
    return arrays, dataset_path, centers, indices, rho, pi, projector, sources


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, variant: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    budget = config["training"]
    if (config["protocol_id"] != "LRKZ_H7_JOINTLY_SHUFFLED_TARGETS_V30" or
            config["status"] != "LOCKED_BEFORE_SHUFFLED_TARGET_TRAINING" or
            activation not in config["systems"].get(system, ()) or
            variant not in config["variants"] or seed not in config["seeds"] or
            config["seeds"] != [0, 1, 2] or
            config["variants"] != ["targets_shuffled"] or
            budget != {"epochs": 400, "batch_size": 256, "auxiliary_center_batch_size": 64,
                       "patience": 50, "learning_rate": .001, "weight_decay": .00001,
                       "gradient_clip_norm": 1.0, "adapter_scale": .01,
                       "rho_loss_weight": .01, "pi_loss_weight": .0001,
                       "checkpoint_selection": "minimum validation prediction MSE only"} or
            config["test_used_for_selection"] or config["appendix_j_certified"] or
            config["paper_faithful_submitted_claim"]):
        raise ValueError("V30 shuffled-target protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V30 requires an explicit CUDA device")
    run_dir = output / system / activation / variant / str(seed)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"V30 run exists: {run_dir}")
    arrays, dataset_path, centers, center_ids, rho_target, pi_target, projector, sources = load_assets(
        workspace, root, config, system, "physics_true", seed)
    permutation = np.random.default_rng(shuffle_seed(config["protocol_id"], system, seed)).permutation(len(center_ids))
    if len(np.unique(permutation)) != len(permutation) or np.array_equal(permutation, np.arange(len(permutation))):
        raise ValueError("V30 target shuffle is not a nontrivial permutation")
    rho_target, pi_target = rho_target[permutation], pi_target[permutation]
    q, z = arrays["q"], arrays["z"]
    train, val, test = (arrays[key].astype(int) for key in ("train", "val", "test"))
    x = ((q - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
    y = ((z - arrays["z_mean"]) / arrays["z_scale"]).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = PaperFaithfulGANR(x.shape[1], y.shape[1], projector, activation,
                              adapter_scale=budget["adapter_scale"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=budget["learning_rate"],
                                  weight_decay=budget["weight_decay"])
    x_val = torch.as_tensor(x[val], device=device)
    y_val = torch.as_tensor(y[val], device=device)
    x_center = torch.as_tensor(x[center_ids], device=device)
    rho_center = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    first_grad = None
    started = time.perf_counter()
    for epoch in range(budget["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(center_ids))
        model.train()
        for step, start in enumerate(range(0, len(order), budget["batch_size"])):
            batch = train[order[start:start + budget["batch_size"]]]
            xb = torch.as_tensor(x[batch], device=device)
            yb = torch.as_tensor(y[batch], device=device)
            center_batch = center_order[
                np.arange(step * budget["auxiliary_center_batch_size"],
                          (step + 1) * budget["auxiliary_center_batch_size"]) % len(center_ids)]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            _, aux = model(x_center[center_batch], return_aux=True)
            prediction_loss = (prediction - yb).square().mean()
            rho_loss = (aux["rho"] - rho_center[center_batch]).square().mean()
            pi_loss = .5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                            torch.sqrt(pi_center[center_batch].clamp_min(0))).square().sum(dim=-1).mean()
            loss = prediction_loss + budget["rho_loss_weight"] * rho_loss + budget["pi_loss_weight"] * pi_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            if first_grad is None:
                first_grad = {name: float(torch.linalg.vector_norm(param.grad).detach().cpu())
                              if param.grad is not None else 0.0
                              for name, param in (("rho", model.rho_head.weight),
                                                  ("pi", model.pi_head.weight),
                                                  ("beta", model.beta_head.weight))}
                if any(value <= 0 for value in first_grad.values()):
                    raise ValueError(f"inactive control head: {first_grad}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), budget["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(x_val) - y_val).square().mean().cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= budget["patience"]:
            break
    if best_state is None:
        raise ValueError("validation selected no checkpoint")
    model.load_state_dict(best_state, strict=True)
    model = model.double().eval()
    with torch.no_grad():
        test_prediction = model(torch.as_tensor(x[test], dtype=torch.float64, device=device)).cpu().numpy()
    target_std = y[test]
    mse = float(np.mean((test_prediction - target_std) ** 2))
    z_prediction = test_prediction * arrays["z_scale"] + arrays["z_mean"]
    if system == "ieee118_acpf":
        full = np.empty((len(test), int(arrays["original_output_dimension"])))
        full[:, arrays["retained_output_indices"].astype(int)] = z_prediction
        full[:, arrays["removed_output_indices"].astype(int)] = arrays["fixed_output_values"]
        z_prediction = full
    physical_system = make_system(system)
    residuals = np.asarray([
        np.linalg.norm(physical_system.residual(state, parameter)) /
        math.sqrt(physical_system.state_dimension)
        for state, parameter in zip(z_prediction, q[test])])
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    vectors_path = run_dir / "predictions_test.npz"
    torch.save({"state_dict": best_state, "seed": seed, "system": system,
                "activation": activation, "variant": variant,
                "protocol_id": config["protocol_id"]}, checkpoint_path)
    np.savez_compressed(vectors_path, test_index=test, prediction_std=test_prediction,
                        physical_prediction=z_prediction, physical_residuals=residuals)
    report = {
        "status": "V30_REVISED_ACTIVE_GANR_SHUFFLED_TARGETS_EXPLORATORY_GATE_UNCERTIFIED",
        "protocol_id": config["protocol_id"], "system": system,
        "activation": activation, "variant": variant, "seed": seed,
        "train_count": len(train), "val_count": len(val), "test_count": len(test),
        "geometry_center_count": len(center_ids), "best_epoch": best_epoch,
        "best_val": best_val, "mse_std": mse,
        "residual_mean": float(residuals.mean()),
        "first_gradient_norms": first_grad,
        "target_shuffle_seed": shuffle_seed(config["protocol_id"], system, seed),
        "target_permutation_sha256": hashlib.sha256(np.ascontiguousarray(permutation).view(np.uint8)).hexdigest(),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_wall_sec": time.perf_counter() - started,
        "test_used_for_selection": False, "appendix_j_certified": False,
        "paper_faithful_submitted_claim": False,
        "source_hashes": {"protocol": sha(config_path), "dataset": sha(dataset_path),
                          "model_code": sha(root / "rebuttal/model.py"),
                          "training_code": sha(Path(__file__)),
                          "checkpoint": sha(checkpoint_path), "vectors": sha(vectors_path),
                          **sources},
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
                 args.out.resolve(), args.system, args.activation,
                 args.variant, args.seed, args.device)
    print(json.dumps({key: result[key] for key in ("system", "activation", "variant", "seed",
                      "best_val", "mse_std", "residual_mean")}, indent=2))


if __name__ == "__main__":
    main()
