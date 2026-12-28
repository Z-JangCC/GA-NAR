"""Train one matched active GANR arm without physics-derived local targets."""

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


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pseudo_targets(x: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    dimension = x.shape[1]
    rng = np.random.default_rng(2026116300 + seed)
    a = rng.normal(size=dimension)
    b = rng.normal(size=(dimension, 2))
    rho_logit = np.clip(.4 * (x @ a) / math.sqrt(dimension), -30, 30)
    rho = 1 / (1 + np.exp(-rho_logit))
    logits = .4 * (x @ b) / math.sqrt(dimension)
    logits -= logits.max(axis=1, keepdims=True)
    raw = np.exp(logits)
    return rho, raw / raw.sum(axis=1, keepdims=True)


def load_inputs(workspace: Path, root: Path, reference: dict,
                system: str, seed: int):
    if system == "ieee118_acpf":
        dataset_path = workspace / reference["ieee_dataset"]
        physical_path = workspace / reference["ieee_physical_targets"]
        random_path = workspace / reference["ieee_random_targets"]
        with np.load(physical_path, allow_pickle=False) as physical:
            centers = physical["centers"]
            indices = physical["center_indices"].astype(int)
        with np.load(random_path, allow_pickle=False) as random:
            projector = random["projectors"][seed]
            if not np.array_equal(indices, random["center_indices"]):
                raise ValueError("V63 IEEE matched train centers changed")
        sources = {"center_bank": sha(physical_path), "random_projectors": sha(random_path)}
    else:
        dataset_path = (workspace / reference["source_release"] / "data_store/processed" /
                        system / "dataset.npz")
        bank_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        with np.load(bank_path, allow_pickle=False) as bank:
            centers = bank["centers"]
            projector = bank["projectors"][seed + 1]
        indices = None
        sources = {"center_and_projector_bank": sha(bank_path)}
    with np.load(dataset_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    train, val, test = (arrays[key].astype(int) for key in ("train", "val", "test"))
    if indices is None:
        train_map = {row.tobytes(): int(index) for index, row in zip(
            train, np.ascontiguousarray(arrays["q"][train]))}
        indices = np.asarray([train_map.get(row.tobytes(), -1)
                              for row in np.ascontiguousarray(centers)])
    dimension = arrays["q"].shape[1]
    rank = int(round(float(np.trace(projector))))
    if (len(indices) != reference["center_count"][system] or
            len(np.unique(indices)) != len(indices) or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, arrays["q"][indices]) or
            projector.shape != (dimension, dimension) or
            not 1 <= rank < dimension or
            not np.allclose(projector, projector.T, rtol=0, atol=1e-10) or
            not np.allclose(projector @ projector, projector, rtol=0, atol=1e-10)):
        raise ValueError("V63 train-only centers or rank-matched random projector invalid")
    return arrays, dataset_path, indices, projector, sources


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, activation: str, variant: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    reference_path = root / config["training_protocol_reference"]
    reference = json.loads(reference_path.read_text())
    budget = config["training"]
    if (config["protocol_id"] != "LRKZ_H7_ADDITIONAL_NO_PHYSICS_CONTROLS_V63" or
            config["status"] != "LOCKED_BEFORE_V63_MODEL_AND_V64_HOLDOUT_OUTCOMES" or
            config["systems"] != reference["systems"] or
            config["seeds"] != [0, 1, 2] or
            config["variants"] != ["random_input_conditioning", "random_uniform_no_physics"] or
            config["training"] != reference["training"] or
            activation not in config["systems"].get(system, ()) or
            variant not in config["variants"] or seed not in config["seeds"] or
            config["test_used_for_training_or_selection"] or
            not config["new_holdout_after_all_checkpoints_freeze"] or
            config["reviewer_specified_control"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V63 no-physics protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V63 requires explicit CUDA device")
    folder = output / system / activation / variant / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    arrays, dataset_path, center_ids, projector, sources = load_inputs(
        workspace, root, reference, system, seed)
    q, z = arrays["q"], arrays["z"]
    train, val, test = (arrays[key].astype(int) for key in ("train", "val", "test"))
    x = ((q - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
    y = ((z - arrays["z_mean"]) / arrays["z_scale"]).astype(np.float32)
    if variant == "random_input_conditioning":
        rho_target, pi_target = pseudo_targets(x[center_ids].astype(np.float64), seed)
    else:
        rho_target = np.full(len(center_ids), .5)
        pi_target = np.full((len(center_ids), 2), .5)
    if (rho_target.shape != (len(center_ids),) or
            pi_target.shape != (len(center_ids), 2) or
            not np.isfinite(rho_target).all() or not np.isfinite(pi_target).all() or
            not np.allclose(pi_target.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("V63 nonphysical target invalid")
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
            center_batch = center_order[
                np.arange(step * budget["auxiliary_center_batch_size"],
                          (step + 1) * budget["auxiliary_center_batch_size"]) % len(center_ids)]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(torch.as_tensor(x[batch], device=device))
            _, aux = model(x_center[center_batch], return_aux=True)
            prediction_loss = (prediction - torch.as_tensor(y[batch], device=device)).square().mean()
            rho_loss = (aux["rho"] - rho_center[center_batch]).square().mean()
            pi_loss = .5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                            torch.sqrt(pi_center[center_batch].clamp_min(0))).square().sum(dim=-1).mean()
            loss = prediction_loss + budget["rho_loss_weight"] * rho_loss + budget["pi_loss_weight"] * pi_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite V63 training loss")
            loss.backward()
            if first_grad is None:
                first_grad = {name: float(torch.linalg.vector_norm(parameter.grad).detach().cpu())
                              if parameter.grad is not None else 0.0
                              for name, parameter in (("rho", model.rho_head.weight),
                                                      ("pi", model.pi_head.weight),
                                                      ("beta", model.beta_head.weight))}
                if any(not math.isfinite(value) or value <= 0 for value in first_grad.values()):
                    raise ValueError(f"inactive V63 control head: {first_grad}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), budget["gradient_clip_norm"])
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float((model(x_val) - y_val).square().mean().cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= budget["patience"]:
            break
    if best_state is None:
        raise ValueError("V63 validation selected no checkpoint")
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "activation": activation,
                "variant": variant, "seed": seed, "protocol_id": config["protocol_id"]},
               checkpoint_path)
    report = {
        "status": "LRKZ_V63_NO_PHYSICS_ACTIVE_VALIDATION_ONLY",
        "system": system, "activation": activation, "variant": variant, "seed": seed,
        "train_count": len(train), "val_count": len(val),
        "geometry_center_count": len(center_ids),
        "best_epoch": best_epoch, "best_val_prediction_mse": best_val,
        "first_gradient_norms": first_grad,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_wall_sec": time.perf_counter() - started,
        "test_used_for_training_or_selection": False,
        "test_evaluation_started": False,
        "no_physical_projector_or_local_targets": True,
        "reviewer_specified_control": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "reference_config": sha(reference_path),
                          "dataset": sha(dataset_path), "model_code": sha(root / "rebuttal/model.py"),
                          "training_code": sha(Path(__file__)),
                          "checkpoint": sha(checkpoint_path), **sources},
    }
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
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                 args.out.resolve(), args.system, args.activation, args.variant,
                 args.seed, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "activation", "variant", "seed", "best_epoch")}, indent=2))


if __name__ == "__main__":
    main()
