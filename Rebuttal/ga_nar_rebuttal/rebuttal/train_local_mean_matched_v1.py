"""Matched V99 physical/physical-mean retraining with a fixed projector."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.train_lrkz_fair_controls_v91 import descriptor_heads


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(workspace: Path, root: Path, output: Path, system: str,
          variant: str, seed: int, device: str,
          prediction_labels: int | None = None) -> dict:
    config_path = root / "configs/local_mean_matched_v1.json"
    config = json.loads(config_path.read_text())
    v99_path = root / config["source_training_config"]
    v99 = json.loads(v99_path.read_text())
    if (config["protocol"] != "LOCAL_MEAN_MATCHED_V1" or
            config["status"] != "VALIDATION_ONLY_BEFORE_NEW_HOLDOUT" or
            system not in config["systems"] or variant not in config["variants"] or
            seed not in config["seeds"] or config["projector_index"] != 0 or
            not config["same_model_graph_and_parameter_count"] or
            not config["stage_b_controller_frozen"] or
            config["test_or_holdout_used_for_selection"] or
            v99["stage_a"]["epochs"] != config["stage_a_epochs"] or
            v99["stage_b"]["epochs"] != config["stage_b_epochs"]):
        raise ValueError("local mean matched protocol mismatch")
    activation = config["systems"][system]
    source = json.loads((root / v99["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    bank_path = root / v99["target_root"] / system / "targets.npz"
    bank_summary_path = bank_path.with_name("summary.json")
    bank_summary = json.loads(bank_summary_path.read_text())
    if (not bank_summary["target_reliability_gate_pass"] or
            bank_summary["source_hashes"]["targets"] != sha(bank_path)):
        raise ValueError("exact target bank invalid")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train_ids, val_ids, test_ids = (data[key].astype(int) for key in
                                        ("train", "val", "test"))
        full_train_ids = train_ids.copy()
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                             ("q_mean", "q_scale", "z_mean", "z_scale"))
    if prediction_labels is not None:
        if system != "ieee118_acpf" or prediction_labels not in (512, 2048):
            raise ValueError("unregistered low-label selection")
        train_ids = np.sort(np.random.default_rng(2026111800 + seed).choice(
            train_ids, prediction_labels, replace=False))
    with np.load(bank_path, allow_pickle=False) as bank:
        indices = bank["center_indices"].astype(int)
        centers = bank["centers"]
        projector = bank["projectors"][0]
        rho_physical = bank["rho"]
        pi_physical = bank["pi"][0]
    if (not np.array_equal(q[indices], centers) or
            not np.isin(indices, full_train_ids).all() or
            np.intersect1d(indices, val_ids).size or
            np.intersect1d(indices, test_ids).size):
        raise ValueError("geometry centers overlap validation or test")
    split = np.random.default_rng(v99["geometry_split_seed"] + seed).permutation(len(indices))
    n_geo_train = int(v99["geometry_center_train_fraction"] * len(indices))
    geo_train, geo_val = split[:n_geo_train], split[n_geo_train:]
    rho_mean = float(rho_physical[geo_train].mean())
    pi_mean = pi_physical[geo_train].mean(axis=0)
    rho_target = rho_physical.copy()
    pi_target = pi_physical.copy()
    if variant == "physical_mean":
        rho_target[:] = rho_mean
        pi_target[:] = pi_mean
    rho_var = max(float(np.var(rho_physical[geo_train])), 1e-8)
    pi_var = max(float(np.var(pi_physical[geo_train, 0])), 1e-8)
    x = ((q-q_mean)/q_scale).astype(np.float32)
    y = ((z-z_mean)/z_scale).astype(np.float32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CalibratedGANR(q.shape[1], z.shape[1], projector, activation,
                           adapter_scale=v99["stage_b"]["adapter_scale"],
                           allocation_temperature=1.0).to(device)
    model.log_allocation_temperature.requires_grad_(False)
    with torch.no_grad():
        model.pi_head.weight.zero_()
        model.pi_head.bias.copy_(torch.as_tensor(np.log(pi_mean),
                                                 dtype=torch.float32, device=device))
        model.log_allocation_temperature.zero_()
    xc = torch.as_tensor(x[indices], device=device)
    rt = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
    pt = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    descriptor_modules = (model.dominant_encoder, model.complement_encoder,
                          model.controller, model.rho_head, model.pi_head)
    descriptor_params = [parameter for module in descriptor_modules
                         for parameter in module.parameters()]
    a = v99["stage_a"]
    optimizer_a = torch.optim.AdamW(descriptor_params, lr=a["learning_rate"],
                                    weight_decay=a["weight_decay"])
    best_a, best_a_epoch, best_a_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(a["epochs"]):
        order = np.random.default_rng(seed*1000003+epoch).permutation(geo_train)
        model.train()
        for start in range(0, len(order), a["batch_size"]):
            ids = order[start:start+a["batch_size"]]
            optimizer_a.zero_grad(set_to_none=True)
            rho_hat, pi_hat = descriptor_heads(model, xc[ids])
            loss = ((rho_hat-rt[ids]).square().mean()/rho_var +
                    (pi_hat-pt[ids]).square().mean()/pi_var)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite descriptor loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(descriptor_params,a["gradient_clip_norm"])
            optimizer_a.step()
        model.eval()
        with torch.no_grad():
            rho_hat, pi_hat = descriptor_heads(model, xc[geo_val])
            score = float(((rho_hat-rt[geo_val]).square().mean()/rho_var +
                           (pi_hat-pt[geo_val]).square().mean()/pi_var).cpu())
        if score < best_a:
            best_a, best_a_epoch = score, epoch
            best_a_state = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
    if best_a_state is None:
        raise ValueError("no descriptor checkpoint")
    model.load_state_dict(best_a_state)
    model.eval()
    with torch.no_grad():
        rho_hat, pi_hat = descriptor_heads(model, xc[geo_val])
        descriptor_rmse = {
            "rho_vs_physical": float((rho_hat-torch.as_tensor(
                rho_physical[geo_val],device=device)).square().mean().sqrt().cpu()),
            "pi_vs_physical": float((pi_hat-torch.as_tensor(
                pi_physical[geo_val],device=device)).square().mean().sqrt().cpu()),
        }
    for module in descriptor_modules:
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    b = v99["stage_b"]
    optimizer_b = torch.optim.AdamW(trainable, lr=b["learning_rate"],
                                    weight_decay=b["weight_decay"])
    xt = torch.as_tensor(x[train_ids], device=device)
    yt = torch.as_tensor(y[train_ids], device=device)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    best_b, best_b_epoch, best_b_state = float("inf"), -1, None
    for epoch in range(b["epochs"]):
        order = np.random.default_rng(seed*1000003+epoch).permutation(len(train_ids))
        model.train()
        for start in range(0, len(order), b["batch_size"]):
            ids = order[start:start+b["batch_size"]]
            optimizer_b.zero_grad(set_to_none=True)
            prediction = model(xt[ids])
            loss = (prediction-yt[ids]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite prediction loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,b["gradient_clip_norm"])
            optimizer_b.step()
        model.eval()
        with torch.no_grad():
            mse = float((model(xv)-yv).square().mean().cpu())
        if mse < best_b:
            best_b, best_b_epoch = mse, epoch
            best_b_state = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
    if best_b_state is None:
        raise ValueError("no prediction checkpoint")
    model.load_state_dict(best_b_state)
    folder = output / system / activation / variant / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_b_state, "system": system,
                "activation": activation, "variant": variant, "seed": seed},
               checkpoint_path)
    report = {"protocol": config["protocol"], "system": system,
              "activation": activation, "variant": variant, "seed": seed,
              "descriptor_best_epoch": best_a_epoch,
              "descriptor_val_rmse": descriptor_rmse,
              "prediction_best_epoch": best_b_epoch,
              "validation_mse": best_b,
              "prediction_label_count": len(train_ids),
              "prediction_label_indices_sha256": hashlib.sha256(
                  np.ascontiguousarray(train_ids).view(np.uint8)).hexdigest(),
              "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
              "stage_b_trainable_parameters": sum(parameter.numel() for parameter in trainable),
              "wall_time": time.perf_counter()-started,
              "test_or_holdout_used_for_selection": False,
              "sources": {"config": sha(config_path), "v99": sha(v99_path),
                          "dataset": sha(dataset_path), "exact_bank": sha(bank_path),
                          "checkpoint": sha(checkpoint_path), "trainer": sha(Path(__file__))}}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for key in ("workspace", "root", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prediction-labels", type=int, default=None)
    args = parser.parse_args()
    report = train(args.workspace.resolve(), args.root.resolve(),
                   args.out.resolve(), args.system, args.variant,
                   args.seed, args.device, args.prediction_labels)
    print(json.dumps({key: report[key] for key in
                      ("system", "activation", "variant", "seed", "validation_mse",
                       "descriptor_val_rmse", "wall_time")}, indent=2))


if __name__ == "__main__":
    main()
