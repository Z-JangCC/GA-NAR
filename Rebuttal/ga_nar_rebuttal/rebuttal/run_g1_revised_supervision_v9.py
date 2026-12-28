"""Train paired revised IEEE candidates with and without exact-trace auxiliary loss."""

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


STATUS = "G1_REVISED_EXACT_TRACE_AUX_EXPLORATORY_GATE_FAILED"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, config_path: Path, output: Path,
        variant: str, seed: int, device: str) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "G1_IEEE_REVISED_EXACT_TRACE_SUPERVISION_V9" or
            config["system"] != "ieee118_acpf" or
            config["variants"] != ["revised_no_aux", "revised_rho_pi_aux"] or
            config["seeds"] != [0, 1, 2] or variant not in config["variants"] or
            seed not in config["seeds"] or config["activation"] != "relu" or
            config["adapter_scale"] != .01 or config["rho_loss_weight"] != .01 or
            config["pi_loss_weight"] != .0001 or
            config["epochs"] != 200 or config["early_stop_patience"] != 50 or
            config["train_batch_size"] != 256 or
            config["auxiliary_center_batch_size"] != 64 or
            config["validation_selection_metric"] != "standardized_prediction_mse_only" or
            config["test_used_for_selection"] or config["paper_faithful_result_allowed"]):
        raise ValueError("G1 revised auxiliary-training protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V9 paired training requires an explicit CUDA device")
    dataset_path = root / config["dataset"]
    target_path = root / config["geometry_targets"]
    verification_path = root / config["target_verification"]
    development_path = root / config["development_lock"]
    verification = json.loads(verification_path.read_text())
    development = json.loads(development_path.read_text())
    locked_scale = next(row["selected"]["adapter_scale"] for row in development["systems"]
                        if row["system"] == "ieee118_acpf")
    if (verification["status"] != "PASS_E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_NOT_CERTIFIED" or
            verification["source_hashes"]["geometry_targets"] != sha(target_path) or
            verification["test_data_used"] or verification["paper_faithful_targets_certified"] or
            locked_scale != config["adapter_scale"] or development["test_used_for_selection"]):
        raise ValueError("V9 train-only revised targets or development scale are not locked")
    run_dir = output / variant / str(seed)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError("V9 model run exists; verify before restarting")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        train, val, test = (dataset[name].astype(int) for name in ("train", "val", "test"))
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
        retained, removed = (dataset[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = dataset["fixed_output_values"]
        original_output_dim = int(dataset["original_output_dimension"])
    with np.load(target_path, allow_pickle=False) as target:
        center_indices, centers = target["center_indices"], target["centers"]
        rho_target, pi_target, projector = (target[key] for key in
                                             ("rho", "pi", "projector"))
    if (not np.isin(center_indices, train).all() or
            np.intersect1d(center_indices, val).size or
            np.intersect1d(center_indices, test).size or
            not np.array_equal(centers, q[center_indices]) or
            rho_target.shape != (1024,) or pi_target.shape != (1024, 2)):
        raise ValueError("V9 auxiliary targets are not bound to train IDs")
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    center_x = x[center_indices]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(torch.device(device))
    model = PaperFaithfulGANR(x.shape[1], y.shape[1], projector, "relu",
                              adapter_scale=config["adapter_scale"]).float().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    x_val = torch.as_tensor(x[val], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(y[val], dtype=torch.float32, device=device)
    x_center = torch.as_tensor(center_x, dtype=torch.float32, device=device)
    rho_center = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pi_center = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        train_order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(center_indices))
        model.train()
        for step, start in enumerate(range(0, len(train_order), config["train_batch_size"])):
            batch = train[train_order[start:start + config["train_batch_size"]]]
            xb = torch.as_tensor(x[batch], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[batch], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = (prediction - yb).square().mean()
            if variant == "revised_rho_pi_aux":
                center_batch = center_order[
                    np.arange(step * config["auxiliary_center_batch_size"],
                              (step + 1) * config["auxiliary_center_batch_size"]) % len(center_order)]
                _, aux = model(x_center[center_batch], return_aux=True)
                rho_loss = (aux["rho"] - rho_center[center_batch]).square().mean()
                pi_loss = .5 * (
                    torch.sqrt(aux["pi"].clamp_min(0)) -
                    torch.sqrt(pi_center[center_batch].clamp_min(0))).square().sum(dim=-1).mean()
                loss = loss + config["rho_loss_weight"] * rho_loss + config["pi_loss_weight"] * pi_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(x_val) - y_val).square().mean().cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["early_stop_patience"]:
            break
    training_wall = time.perf_counter() - started
    if best_state is None:
        raise ValueError("V9 model selected no validation checkpoint")
    model.load_state_dict(best_state)
    model = model.double().eval()
    with torch.no_grad():
        test_prediction = model(torch.as_tensor(x[test], dtype=torch.float64,
                                                      device=device)).cpu().numpy()
        _, aux = model(torch.as_tensor(center_x, dtype=torch.float64,
                                      device=device), return_aux=True)
        rho_prediction = aux["rho"].cpu().numpy()
        pi_prediction = aux["pi"].cpu().numpy()
    physical_prediction = test_prediction * z_scale + z_mean
    full_prediction = np.empty((len(test), original_output_dim), dtype=float)
    full_prediction[:, retained] = physical_prediction
    full_prediction[:, removed] = fixed
    system = make_system("ieee118_acpf")
    physical_residuals = np.asarray([
        np.linalg.norm(system.residual(state, parameter)) / math.sqrt(system.state_dimension)
        for state, parameter in zip(full_prediction, q[test])])
    mse = float(np.mean((test_prediction - y[test]) ** 2))
    residual_mean = float(physical_residuals.mean())
    rho_target_mse = float(np.mean((rho_prediction - rho_target) ** 2))
    pi_target_hellinger = float(.5 * np.mean(np.sum(
        (np.sqrt(pi_prediction) - np.sqrt(pi_target)) ** 2, axis=1)))
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    vectors = run_dir / "predictions_test.npz"
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed,
                "status": STATUS}, checkpoint)
    np.savez_compressed(vectors, test_index=test,
                        prediction_std=test_prediction,
                        physical_prediction=full_prediction,
                        physical_residuals=physical_residuals)
    report = {"status": STATUS, "protocol_id": config["protocol_id"],
              "system": "ieee118_acpf", "variant": variant, "seed": seed,
              "train_count": len(train), "val_count": len(val),
              "test_count": len(test), "geometry_target_count": len(center_indices),
              "adapter_scale": config["adapter_scale"],
              "rho_loss_weight": (config["rho_loss_weight"] if variant == "revised_rho_pi_aux" else 0),
              "pi_loss_weight": (config["pi_loss_weight"] if variant == "revised_rho_pi_aux" else 0),
              "best_epoch": best_epoch, "best_val": best_val,
              "standardized_test_mse": mse,
              "physical_residual_mean": residual_mean,
              "physical_residual_sample_sd": float(np.std(physical_residuals, ddof=1)),
              "train_center_rho_target_mse": rho_target_mse,
              "train_center_pi_target_hellinger": pi_target_hellinger,
              "training_wall_sec": training_wall,
              "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
              "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()
                                          if parameter.requires_grad),
              "device": device, "tf32_allowed": False,
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "geometry_targets_certified": False,
              "geometry_gate_status": "NOT_CERTIFIED",
              "source_hashes": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "geometry_targets": sha(target_path),
                                "target_verification": sha(verification_path),
                                "development_lock": sha(development_path),
                                "checkpoint": sha(checkpoint),
                                "prediction_vectors": sha(vectors),
                                "code": sha(Path(__file__))},
              "scope": "Paired same-projector revised Eq9-14 path with and without train-only exact-trace rho/pi auxiliary loss. Validation MSE selects checkpoints; test MSE and physical residual are reported only as exploratory outcomes under a failed geometry gate."}
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out, args.variant, args.seed,
                 args.device)
    print(json.dumps({key: report[key] for key in
                      ("status", "variant", "seed", "best_val",
                       "standardized_test_mse", "physical_residual_mean")}, indent=2))


if __name__ == "__main__":
    main()
