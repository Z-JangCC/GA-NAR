"""Matched descriptor-only gate training on physical operating sweeps."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedActivation
from ganar_lw_independent.training.trainer import order_for, seed_everything, train_model
from ganar.systems import make_system
from rebuttal.kernel_local_gate_v1 import KernelLocalGate, feature_basis, fit_physical_kernel
from rebuttal.prepare_local_physical_stress_v1 import _kuramoto_modes


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bases_for(system: str, projector: np.ndarray, qscale: np.ndarray):
    if system == "nonlinear_heat_fem":
        return [("source_modes", np.eye(16)[:, :2], False)]
    projected, absolute = feature_basis(projector, system)
    candidates = [("projected", projected, absolute)]
    if system == "kuramoto64":
        physics = make_system(system)
        laplacian = np.diag(physics.A.sum(axis=1))-physics.A
        modes = _kuramoto_modes(physics)
        linear = np.linalg.solve(laplacian[:63,:63].T,modes)
        feature = np.column_stack((projected, qscale[:,None]*linear))
        candidates.append(("projected_plus_linear_modes",feature,True))
    return candidates


def train(root: Path, output: Path, system: str, variant: str, seed: int,
          scale: float, rho_gain: float, pi_gain: float, device: str) -> dict:
    config_path = root / "configs/kernel_local_stress_validation_v1.json"
    config = json.loads(config_path.read_text())
    spec = config["systems"].get(system)
    if (config["protocol"] != "KERNEL_LOCAL_STRESS_VALIDATION_V1" or
            config["status"] != "TRAIN_AND_VALIDATION_ONLY_BEFORE_NEW_TEST" or
            spec is None or variant not in config["variants"] or
            seed not in config["seeds"] or scale not in spec["scales"] or
            rho_gain not in spec["rho_gains"] or pi_gain not in spec["pi_gains"] or
            not config["test_data_not_generated_until_lock"]):
        raise ValueError("stress training protocol mismatch")
    dataset_path = root / config["dataset_root"] / system / "dataset.npz"
    target_path = root / config["target_root"] / system / "full_512/targets.npz"
    data_manifest = json.loads(dataset_path.with_name("manifest.json").read_text())
    target_summary = json.loads(target_path.with_name("summary.json").read_text())
    if (data_manifest["sources"]["dataset"] != sha(dataset_path) or
            target_summary["sources"]["targets"] != sha(target_path) or
            target_summary["rho_split_over_sd"] > .05 or
            target_summary["pi_split_over_sd"] > .05):
        raise ValueError("stress data/target provenance or reliability failed")
    with np.load(dataset_path,allow_pickle=False) as data:
        qtrain,qval,qgeo=(data[k] for k in ("qtrain","qval","qgeo"))
        ztrain,zval=(data[k] for k in ("ztrain","zval"))
        qmean,qscale,zmean,zscale=(data[k] for k in
                                   ("q_mean","q_scale","z_mean","z_scale"))
    with np.load(target_path,allow_pickle=False) as target:
        if not np.array_equal(target["q"],qgeo):
            raise ValueError("stress geometry target alignment failed")
        rho,pi,projector=(target[k] for k in ("rho","pi","projector"))
    xtrain=((qtrain-qmean)/qscale).astype(np.float32)
    xval=((qval-qmean)/qscale).astype(np.float32)
    xgeo=((qgeo-qmean)/qscale).astype(np.float32)
    ytrain=((ztrain-zmean)/zscale).astype(np.float32)
    yval=((zval-zmean)/zscale).astype(np.float32)
    anchor_path = output / "anchors" / system / str(seed) / "checkpoint.pt"
    if anchor_path.exists():
        anchor = MatchedActivation(qtrain.shape[1],ztrain.shape[1],spec["activation"])
        anchor.load_state_dict(torch.load(anchor_path,map_location="cpu",weights_only=True))
        anchor_metrics=json.loads(anchor_path.with_name("metrics.json").read_text())
    else:
        seed_everything(seed)
        anchor=MatchedActivation(qtrain.shape[1],ztrain.shape[1],spec["activation"])
        fit_anchor=train_model(anchor,xtrain,ytrain,xval,yval,seed=seed,
                               epochs=config["anchor_epochs"],
                               batch_size=config["anchor_batch_size"],
                               lr_max=1e-3,patience=80,
                               order_namespace="local_physical_stress_anchor_v1")
        anchor_metrics={"seed":seed,"validation_mse":fit_anchor.best_val,
                        "best_epoch":fit_anchor.best_epoch,
                        "label_count":len(qtrain)}
        anchor_path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(anchor.cpu().state_dict(),anchor_path)
        anchor_path.with_name("metrics.json").write_text(
            json.dumps(anchor_metrics,indent=2)+"\n")
    split=np.random.default_rng(2026111950+seed).permutation(len(qgeo))
    geotrain,geoval=split[:int(.8*len(qgeo))],split[int(.8*len(qgeo)):]
    candidates=[]
    for name,basis,absolute in bases_for(system,projector,qscale):
        fit=fit_physical_kernel(xgeo,rho,pi,geotrain,geoval,basis,absolute)
        candidates.append((fit["descriptor_val_normalized_mse"],name,fit))
    _,feature_name,fit=min(candidates,key=lambda x:x[0])
    seed_everything(seed)
    model=KernelLocalGate(anchor,fit,variant=="physical",scale,
                          (rho_gain,pi_gain)).to(device).float()
    trainable=[parameter for parameter in model.parameters() if parameter.requires_grad]
    if sum(p.numel() for p in trainable)!=2048:
        raise ValueError("unexpected gate parameter count")
    opt=torch.optim.AdamW(trainable,lr=3e-4,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,T_max=config["adapter_epochs"],eta_min=1e-5)
    xt=torch.as_tensor(xtrain,device=device)
    yt=torch.as_tensor(ytrain,device=device)
    xv=torch.as_tensor(xval,device=device)
    yv=torch.as_tensor(yval,device=device)
    pred_scale=.1/max(anchor_metrics["validation_mse"],1e-12)
    for epoch in range(config["adapter_epochs"]):
        model.train()
        order=order_for(seed,epoch,len(xtrain),"kernel_local_stress_adapter_v1")
        for start in range(0,len(order),config["adapter_batch_size"]):
            ids=order[start:start+config["adapter_batch_size"]]
            pred=model(xt[ids])
            loss=pred_scale*(pred-yt[ids]).square().mean()
            if not torch.isfinite(loss):raise ValueError("nonfinite stress adapter loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.0)
            opt.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        val_mse=float((model(xv)-yv).square().mean().cpu())
        model(torch.as_tensor(xgeo[geoval],device=device),return_diagnostics=True)
        diag=model.last
        descriptor_rmse={
            "rho":float((diag["rho"]-torch.as_tensor(rho[geoval],dtype=torch.float32,device=device)).square().mean().sqrt().cpu()),
            "pi":float((diag["pi"]-torch.as_tensor(pi[geoval],dtype=torch.float32,device=device)).square().mean().sqrt().cpu())}
        ratios=diag["layer_ratios"].cpu().numpy().tolist()
    folder=(output/"runs"/system/f"scale_{scale:g}"/f"gain_{rho_gain:g}_{pi_gain:g}"/
            variant/str(seed))
    folder.mkdir(parents=True,exist_ok=False)
    checkpoint_path=folder/"checkpoint.pt"
    torch.save(model.cpu().state_dict(),checkpoint_path)
    result={"protocol":config["protocol"],"system":system,
            "activation":spec["activation"],"variant":variant,"seed":seed,
            "scale":scale,"rho_gain":rho_gain,"pi_gain":pi_gain,
            "validation_mse":val_mse,"anchor_validation_mse":anchor_metrics["validation_mse"],
            "feature_kind":feature_name,"controller_gamma":fit["gamma"],
            "controller_ridge":fit["ridge"],
            "controller_inner_normalized_mse":fit["descriptor_val_normalized_mse"],
            "controller_geometry_rmse":descriptor_rmse,
            "modulation_gate_rms_ratios":ratios,
            "active_parameter_count":2048,"epochs":config["adapter_epochs"],
            "test_access":False,
            "sources":{"config":sha(config_path),"dataset":sha(dataset_path),
                       "targets":sha(target_path),"anchor":sha(anchor_path),
                       "checkpoint":sha(checkpoint_path),"trainer":sha(Path(__file__))}}
    (folder/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--system",required=True)
    p.add_argument("--variant",required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--scale",type=float,required=True)
    p.add_argument("--rho-gain",type=float,required=True)
    p.add_argument("--pi-gain",type=float,required=True)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    result=train(a.root.resolve(),a.out.resolve(),a.system,a.variant,a.seed,
                 a.scale,a.rho_gain,a.pi_gain,a.device)
    print(json.dumps({key:result[key] for key in
                      ("system","scale","rho_gain","pi_gain","variant","seed",
                       "validation_mse","feature_kind","controller_geometry_rmse")},indent=2))


if __name__=="__main__":main()
