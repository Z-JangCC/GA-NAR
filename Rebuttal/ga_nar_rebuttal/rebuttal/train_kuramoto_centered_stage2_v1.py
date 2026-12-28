"""Continue both Kuramoto arms from the same mean-trained static gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.training.trainer import order_for, seed_everything
from rebuttal.centered_v99_gate_v1 import CenteredV99Gate
from rebuttal.kernel_local_gate_v1 import fit_physical_kernel
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.train_kernel_local_stress_v1 import bases_for


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root: Path, output: Path, variant: str, seed: int,
        epochs: int, device: str) -> dict:
    config_path = root / "configs/kuramoto_centered_stage2_v1.json"
    config = json.loads(config_path.read_text())
    if (config["protocol"] != "KURAMOTO_CENTERED_STAGE2_V1" or
            config["status"] != "VALIDATION_ONLY_BEFORE_FRESH_HOLDOUT" or
            variant not in config["variants"] or seed not in config["seeds"] or
            epochs not in config["stage2_epochs"] or
            not config["same_stage1_checkpoint_within_pair"] or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("Kuramoto stage-2 protocol mismatch")
    system = config["system"]
    dataset_path = Path("GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed") / system / "dataset.npz"
    bank_path = root / config["source_exact_targets"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train_ids, val_ids, test_ids = (data[k].astype(int) for k in
                                        ("train", "val", "test"))
        qmean, qscale, zmean, zscale = (data[k] for k in
                                         ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(bank_path, allow_pickle=False) as bank:
        indices = bank["center_indices"].astype(int)
        rho, pi, projector = bank["rho"], bank["pi"][0], bank["projectors"][0]
    if not np.isin(indices, train_ids).all() or np.intersect1d(indices, val_ids).size or np.intersect1d(indices, test_ids).size:
        raise ValueError("stage-2 geometry overlap")
    x = ((q-qmean)/qscale).astype(np.float32)
    y = ((z-zmean)/zscale).astype(np.float32)
    stage1_folder = root / config["source_stage1"] / str(seed)
    stage1_metric = json.loads((stage1_folder / "metrics.json").read_text())
    stage1_path = stage1_folder / "checkpoint.pt"
    if (stage1_metric["sources"]["checkpoint"] != sha(stage1_path) or
            stage1_metric["variant"] != "physical_mean"):
        raise ValueError("shared stage-1 mean checkpoint invalid")
    stage1_state = torch.load(stage1_path, map_location="cpu", weights_only=True)
    split = np.random.default_rng(2026119101+seed).permutation(len(indices))
    ntrain = int(.8*len(indices))
    geo_train, geo_val = split[:ntrain], split[ntrain:]
    candidates = []
    for name, basis, absolute in bases_for(system, projector, qscale):
        fit = fit_physical_kernel(x[indices], rho, pi, geo_train,
                                  geo_val, basis, absolute)
        candidates.append((fit["descriptor_val_normalized_mse"], name, fit))
    _, feature_name, fit = min(candidates, key=lambda item: item[0])
    if (feature_name != stage1_metric["feature_kind"] or
            abs(fit["gamma"]-stage1_metric["controller_gamma"]) > 1e-10 or
            fit["ridge"] != stage1_metric["controller_ridge"]):
        raise ValueError("stage-2 kernel differs from frozen mean arm")
    target_sd = np.std(np.c_[rho[geo_train], pi[geo_train, 0]], axis=0)
    base = CalibratedGANR(63, 63, projector, "relu", adapter_scale=.1,
                          allocation_temperature=1.)
    model = CenteredV99Gate(base, fit, False, .1, target_sd, .1, .1)
    model.load_state_dict(stage1_state, strict=True)
    if variant == "physical":
        with torch.no_grad():
            model.dual.copy_(torch.as_tensor(fit["dual_physical"], dtype=model.dual.dtype))
    seed_everything(seed)
    model = model.to(device).float()
    params = [model.static_gate, model.rho_gate, model.pi_gate]
    if sum(p.numel() for p in params) != config["stage2_trainable_parameters"]:
        raise ValueError("stage-2 capacity mismatch")
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    xt = torch.as_tensor(x[train_ids], device=device)
    yt = torch.as_tensor(y[train_ids], device=device)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    loss_scale = .1/max(stage1_metric["base_validation_mse"], 1e-12)
    for epoch in range(epochs):
        model.train()
        order = order_for(seed, epoch, len(train_ids), "kuramoto_centered_stage2_v1")
        for start in range(0, len(order), config["batch_size"]):
            ids = order[start:start+config["batch_size"]]
            pred = model(xt[ids])
            loss = loss_scale*(pred-yt[ids]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite Kuramoto stage-2 loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        val_mse = float((model(xv)-yv).square().mean().cpu())
        model(torch.as_tensor(x[indices[geo_val]], device=device), return_diagnostics=True)
        ratio = model.last["layer_ratios"].cpu().numpy().tolist()
    folder = output / f"epochs_{epochs}" / variant / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = folder / "checkpoint.pt"
    torch.save(model.cpu().state_dict(), checkpoint)
    result = {"protocol": config["protocol"], "system": system,
              "variant": variant, "seed": seed, "stage2_epochs": epochs,
              "validation_mse": val_mse,
              "stage1_validation_mse": stage1_metric["validation_mse"],
              "feature_kind": feature_name,
              "controller_gamma": fit["gamma"],
              "controller_ridge": fit["ridge"],
              "modulation_gate_rms_ratios": ratio,
              "rho_gate_norm": float(model.rho_gate.detach().norm()),
              "pi_gate_norm": float(model.pi_gate.detach().norm()),
              "trainable_parameter_count": sum(p.numel() for p in params),
              "test_access": False,
              "sources": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "targets": sha(bank_path), "stage1_checkpoint": sha(stage1_path),
                          "checkpoint": sha(checkpoint), "trainer": sha(Path(__file__))}}
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.root.resolve(), args.out.resolve(), args.variant,
                 args.seed, args.epochs, args.device)
    print(json.dumps({key: result[key] for key in
                      ("variant", "seed", "stage2_epochs", "validation_mse",
                       "rho_gate_norm", "pi_gate_norm")}, indent=2))


if __name__ == "__main__":
    main()
