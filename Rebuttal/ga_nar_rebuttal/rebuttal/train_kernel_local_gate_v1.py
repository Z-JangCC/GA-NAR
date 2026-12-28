"""Validation-only same-budget physical versus mean gate adapters."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedActivation
from ganar_lw_independent.training.trainer import order_for, seed_everything, train_model
from rebuttal.kernel_local_gate_v1 import (KernelLocalGate, feature_basis,
                                          fit_physical_kernel)
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(workspace: Path, root: Path, output: Path, system: str,
        labels: int, scale: float, variant: str, seed: int, device: str) -> dict:
    config_path = root / "configs/kernel_local_gate_validation_v1.json"
    config = json.loads(config_path.read_text())
    system_config = config["systems"].get(system)
    if (config["protocol"] != "KERNEL_LOCAL_GATE_VALIDATION_V1" or
            config["status"] != "VALIDATION_ONLY_BEFORE_FRESH_TEST" or
            system_config is None or labels not in system_config["label_budgets"] or
            scale not in config["modulation_scales"] or
            variant not in config["variants"] or seed not in config["seeds"] or
            not config["same_anchor_projector_kernel_and_active_parameter_count_within_pair"] or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("kernel local gate protocol mismatch")
    source_config = json.loads((root / config["source_training_config"]).read_text())
    source = json.loads((root / source_config["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    bank_path = root / source_config["target_root"] / system / "targets.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                             ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(bank_path, allow_pickle=False) as bank:
        indices = bank["center_indices"].astype(int)
        centers = bank["centers"]
        rho, pi, projector = bank["rho"], bank["pi"][0], bank["projectors"][0]
    if (not np.array_equal(q[indices], centers) or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size):
        raise ValueError("train geometry leakage")
    label_ids = np.sort(np.random.default_rng(2026111800+seed).choice(
        train, labels, replace=False))
    x = ((q-q_mean)/q_scale).astype(np.float32)
    y = ((z-z_mean)/z_scale).astype(np.float32)
    anchor_path = output / "anchors" / system / str(labels) / str(seed) / "checkpoint.pt"
    anchor = MatchedActivation(q.shape[1], z.shape[1], system_config["activation"])
    if anchor_path.exists():
        anchor.load_state_dict(torch.load(anchor_path,map_location="cpu",weights_only=True))
        anchor_metrics = json.loads(anchor_path.with_name("metrics.json").read_text())
    else:
        seed_everything(seed)
        anchor = MatchedActivation(q.shape[1], z.shape[1], system_config["activation"])
        anchor_metrics_raw = train_model(
            anchor, x[label_ids], y[label_ids], x[val], y[val],
            seed=seed, epochs=config["anchor_epochs"], batch_size=config["anchor_batch_size"],
            lr_max=1e-3, patience=80, order_namespace="kernel_local_anchor_v1")
        anchor_metrics = {"seed":seed,"labels":labels,
                          "validation_mse":anchor_metrics_raw.best_val,
                          "best_epoch":anchor_metrics_raw.best_epoch,
                          "label_indices_sha256":hashlib.sha256(
                              np.ascontiguousarray(label_ids).view(np.uint8)).hexdigest()}
        anchor_path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(anchor.cpu().state_dict(),anchor_path)
        anchor_path.with_name("metrics.json").write_text(
            json.dumps(anchor_metrics,indent=2)+"\n")
    split = np.random.default_rng(source_config["geometry_split_seed"]+seed).permutation(len(indices))
    n_geometry_train = int(source_config["geometry_center_train_fraction"]*len(indices))
    geometry_train, geometry_val = split[:n_geometry_train], split[n_geometry_train:]
    basis, absolute = feature_basis(projector, system)
    fit = fit_physical_kernel(x[indices], rho, pi, geometry_train,
                              geometry_val, basis, absolute)
    seed_everything(seed)
    model = KernelLocalGate(anchor, fit, variant=="physical", scale,
                            system_config["local_gain"]).to(device).float()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in trainable) != 2048:
        raise ValueError("unexpected active parameter count")
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,T_max=config["adapter_epochs"],eta_min=1e-5)
    xt = torch.as_tensor(x[label_ids],device=device)
    yt = torch.as_tensor(y[label_ids],device=device)
    xv = torch.as_tensor(x[val],device=device)
    yv = torch.as_tensor(y[val],device=device)
    pred_scale = .1/max(anchor_metrics["validation_mse"],1e-12)
    for epoch in range(config["adapter_epochs"]):
        model.train()
        order = order_for(seed,epoch,len(label_ids),"kernel_local_adapter_v1")
        for start in range(0,len(order),config["adapter_batch_size"]):
            ids = order[start:start+config["adapter_batch_size"]]
            prediction = model(xt[ids])
            loss = pred_scale*(prediction-yt[ids]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite gate adapter loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.0)
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        val_mse = float((model(xv)-yv).square().mean().cpu())
        model(torch.as_tensor(x[indices[geometry_val]],device=device),
              return_diagnostics=True)
        diag = model.last
        controller_rmse = {
            "rho":float((diag["rho"]-torch.as_tensor(
                rho[geometry_val],dtype=torch.float32,device=device)).square().mean().sqrt().cpu()),
            "pi":float((diag["pi"]-torch.as_tensor(
                pi[geometry_val],dtype=torch.float32,device=device)).square().mean().sqrt().cpu())}
        modulation_ratios = diag["layer_ratios"].cpu().numpy().tolist()
    folder = output / "runs" / system / str(labels) / f"scale_{scale:g}" / variant / str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save(model.cpu().state_dict(),checkpoint_path)
    report = {"protocol":config["protocol"],"system":system,
              "activation":system_config["activation"],"variant":variant,
              "seed":seed,"labels":labels,"scale":scale,
              "local_gain":system_config["local_gain"],
              "validation_mse":val_mse,"anchor_validation_mse":anchor_metrics["validation_mse"],
              "prediction_label_indices_sha256":anchor_metrics["label_indices_sha256"],
              "controller_geometry_rmse":controller_rmse,
              "controller_gamma":fit["gamma"],"controller_ridge":fit["ridge"],
              "controller_inner_normalized_mse":fit["descriptor_val_normalized_mse"],
              "modulation_gate_rms_ratios":modulation_ratios,
              "active_parameter_count":sum(p.numel() for p in trainable),
              "total_parameter_count":sum(p.numel() for p in model.parameters()),
              "epochs":config["adapter_epochs"],"test_access":False,
              "sources":{"config":sha(config_path),"dataset":sha(dataset_path),
                         "bank":sha(bank_path),"anchor":sha(anchor_path),
                         "checkpoint":sha(checkpoint_path),"trainer":sha(Path(__file__))}}
    (folder/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def main():
    parser=argparse.ArgumentParser()
    for name in ("workspace","root","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--system",required=True)
    parser.add_argument("--labels",type=int,required=True)
    parser.add_argument("--scale",type=float,required=True)
    parser.add_argument("--variant",required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    result=run(args.workspace.resolve(),args.root.resolve(),args.out.resolve(),
               args.system,args.labels,args.scale,args.variant,args.seed,args.device)
    print(json.dumps({key:result[key] for key in
                      ("system","labels","scale","variant","seed","validation_mse",
                       "controller_geometry_rmse","modulation_gate_rms_ratios")},indent=2))


if __name__=="__main__":main()
