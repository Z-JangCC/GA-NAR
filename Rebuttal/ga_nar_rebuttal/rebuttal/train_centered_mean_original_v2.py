"""Centered local-gate continuation on original Kuramoto/Heat V99 means."""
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
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.train_kernel_local_stress_v1 import bases_for


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(workspace: Path, root: Path, output: Path, system: str,
        variant: str, seed: int, scale: float, epochs: int, device: str) -> dict:
    config_path = root / "configs/centered_mean_original_v2.json"
    config = json.loads(config_path.read_text())
    spec = config["systems"].get(system)
    if (config["protocol"] != "CENTERED_MEAN_ORIGINAL_V2" or
            config["status"] != "VALIDATION_ONLY_BEFORE_FRESH_HOLDOUT" or
            spec is None or variant not in config["variants"] or
            seed not in config["seeds"] or scale not in config["scales"] or
            epochs not in config["epochs"] or
            not config["base_predictor_frozen"] or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("original-system centered protocol mismatch")
    v99 = json.loads((root / config["source_training_config"]).read_text())
    source = json.loads((root / v99["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    bank_path = root / v99["target_root"] / system / "targets.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train_ids, val_ids, test_ids = (data[key].astype(int) for key in
                                        ("train", "val", "test"))
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                             ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(bank_path, allow_pickle=False) as bank:
        indices = bank["center_indices"].astype(int)
        projector = bank["projectors"][0]
        rho, pi = bank["rho"], bank["pi"][0]
        if not np.array_equal(q[indices], bank["centers"]):
            raise ValueError("exact target alignment failed")
    if (not np.isin(indices, train_ids).all() or
            np.intersect1d(indices, val_ids).size or
            np.intersect1d(indices, test_ids).size):
        raise ValueError("original geometry leakage")
    base_folder = (root / "rebuttal_runs/LOCAL_MEAN_MATCHED_V1" / system /
                   spec["activation"] / "physical_mean" / str(seed))
    base_metric = json.loads((base_folder / "metrics.json").read_text())
    base_path = base_folder / "checkpoint.pt"
    if base_metric["sources"]["checkpoint"] != sha(base_path):
        raise ValueError("mean-trained base source mismatch")
    base = CalibratedGANR(q.shape[1], z.shape[1], projector, spec["activation"],
                          adapter_scale=v99["stage_b"]["adapter_scale"],
                          allocation_temperature=1.0)
    base.load_state_dict(torch.load(base_path, map_location="cpu", weights_only=True)["state_dict"])
    x = ((q-q_mean)/q_scale).astype(np.float32)
    y = ((z-z_mean)/z_scale).astype(np.float32)
    split = np.random.default_rng(v99["geometry_split_seed"]+seed).permutation(len(indices))
    n_train = int(v99["geometry_center_train_fraction"]*len(indices))
    geo_train, geo_val = split[:n_train], split[n_train:]
    candidates = []
    for name, basis, absolute in bases_for(system, projector, q_scale):
        fit = fit_physical_kernel(x[indices], rho, pi, geo_train, geo_val,
                                  basis, absolute)
        candidates.append((fit["descriptor_val_normalized_mse"], name, fit))
    _, feature_name, fit = min(candidates, key=lambda item: item[0])
    target_sd = np.std(np.c_[rho[geo_train], pi[geo_train, 0]], axis=0)
    seed_everything(seed)
    model = CenteredV99Gate(base, fit, variant == "physical", scale,
                            target_sd, spec["rho_gain"], spec["pi_gain"]).to(device).float()
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if sum(parameter.numel() for parameter in params) != config["extra_gate_parameters"]:
        raise ValueError("gate parameter count mismatch")
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    xt = torch.as_tensor(x[train_ids], device=device)
    yt = torch.as_tensor(y[train_ids], device=device)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    prediction_scale = .1/max(base_metric["validation_mse"], 1e-12)
    for epoch in range(epochs):
        model.train()
        order = order_for(seed, epoch, len(train_ids), "centered_original_v99_adapter_v2")
        for start in range(0, len(order), config["batch_size"]):
            ids = order[start:start+config["batch_size"]]
            prediction = model(xt[ids])
            loss = prediction_scale*(prediction-yt[ids]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite original-system correction")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        val_mse = float((model(xv)-yv).square().mean().cpu())
        model(torch.as_tensor(x[indices[geo_val]], device=device), return_diagnostics=True)
        ratios = model.last["layer_ratios"].cpu().numpy().tolist()
        descriptor_rmse = {
            "rho": float((model.last["rho"]-torch.as_tensor(
                rho[geo_val], dtype=torch.float32, device=device)).square().mean().sqrt().cpu()),
            "pi": float((model.last["pi"]-torch.as_tensor(
                pi[geo_val], dtype=torch.float32, device=device)).square().mean().sqrt().cpu())}
    folder = output / system / f"scale_{scale:g}" / f"epochs_{epochs}" / variant / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = folder / "checkpoint.pt"
    torch.save(model.cpu().state_dict(), checkpoint)
    result = {"protocol": config["protocol"], "system": system,
              "activation": spec["activation"], "variant": variant,
              "seed": seed, "scale": scale, "epochs": epochs,
              "rho_gain": spec["rho_gain"], "pi_gain": spec["pi_gain"],
              "validation_mse": val_mse, "base_validation_mse": base_metric["validation_mse"],
              "feature_kind": feature_name, "controller_gamma": fit["gamma"],
              "controller_ridge": fit["ridge"], "controller_rmse": descriptor_rmse,
              "modulation_gate_rms_ratios": ratios,
              "static_gate_norm": float(model.static_gate.detach().norm()),
              "rho_gate_norm": float(model.rho_gate.detach().norm()),
              "pi_gate_norm": float(model.pi_gate.detach().norm()),
              "trainable_parameter_count": sum(parameter.numel() for parameter in params),
              "test_access": False,
              "sources": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "exact_bank": sha(bank_path), "base_checkpoint": sha(base_path),
                          "checkpoint": sha(checkpoint), "trainer": sha(Path(__file__))}}
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(), args.out.resolve(),
                 args.system, args.variant, args.seed, args.scale, args.epochs, args.device)
    print(json.dumps({key: result[key] for key in
                      ("system", "variant", "seed", "scale", "epochs",
                       "validation_mse", "feature_kind", "controller_rmse")}, indent=2))


if __name__ == "__main__":
    main()
