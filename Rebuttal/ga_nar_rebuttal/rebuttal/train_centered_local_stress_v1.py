"""Matched physical-versus-mean training of centered local gate corrections."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedActivation
from ganar_lw_independent.training.trainer import order_for, seed_everything
from rebuttal.centered_physical_gate_v1 import CenteredPhysicalGate
from rebuttal.kernel_local_gate_v1 import fit_physical_kernel
from rebuttal.train_kernel_local_stress_v1 import bases_for


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(root: Path, output: Path, system: str, variant: str,
          seed: int, scale: float, device: str) -> dict:
    config_path=root/"configs/centered_local_stress_validation_v1.json"
    config=json.loads(config_path.read_text())
    spec=config["systems"].get(system)
    if (config["protocol"]!="CENTERED_LOCAL_STRESS_VALIDATION_V1" or
            config["status"]!="VALIDATION_ONLY_BEFORE_NEW_TEST" or
            spec is None or variant not in config["variants"] or
            seed not in config["seeds"] or scale not in config["scale_grid"] or
            config["test_data_access"] or
            not config["same_frozen_anchor_and_kernel_basis_within_pair"]):
        raise ValueError("centered local stress protocol mismatch")
    dataset_path=root/"rebuttal_runs/LOCAL_PHYSICAL_STRESS_V1"/system/"dataset.npz"
    target_path=root/"rebuttal_runs/LOCAL_PHYSICAL_STRESS_TARGETS_V1"/system/"full_512/targets.npz"
    with np.load(dataset_path,allow_pickle=False) as data:
        qtrain,qval,qgeo=(data[k] for k in ("qtrain","qval","qgeo"))
        ztrain,zval=(data[k] for k in ("ztrain","zval"))
        qmean,qscale,zmean,zscale=(data[k] for k in
                                   ("q_mean","q_scale","z_mean","z_scale"))
    with np.load(target_path,allow_pickle=False) as target:
        if not np.array_equal(target["q"],qgeo):
            raise ValueError("centered target alignment invalid")
        rho,pi,projector=(target[k] for k in ("rho","pi","projector"))
    xtrain=((qtrain-qmean)/qscale).astype(np.float32)
    xval=((qval-qmean)/qscale).astype(np.float32)
    xgeo=((qgeo-qmean)/qscale).astype(np.float32)
    ytrain=((ztrain-zmean)/zscale).astype(np.float32)
    yval=((zval-zmean)/zscale).astype(np.float32)
    anchor_path=(root/"rebuttal_runs/KERNEL_LOCAL_STRESS_VALIDATION_V1/anchors"/
                 system/str(seed)/"checkpoint.pt")
    if not anchor_path.exists():
        raise FileNotFoundError(f"matched anchor must be frozen first: {anchor_path}")
    anchor_metrics=json.loads(anchor_path.with_name("metrics.json").read_text())
    anchor=MatchedActivation(qtrain.shape[1],ztrain.shape[1],spec["activation"])
    anchor.load_state_dict(torch.load(anchor_path,map_location="cpu",weights_only=True))
    split=np.random.default_rng(2026111950+seed).permutation(len(qgeo))
    ntrain=int(.8*len(qgeo))
    geometry_train,geometry_val=split[:ntrain],split[ntrain:]
    candidates=[]
    for name,basis,absolute in bases_for(system,projector,qscale):
        fit=fit_physical_kernel(xgeo,rho,pi,geometry_train,geometry_val,basis,absolute)
        candidates.append((fit["descriptor_val_normalized_mse"],name,fit))
    _,feature_name,fit=min(candidates,key=lambda item:item[0])
    target_sd=np.std(np.c_[rho[geometry_train],pi[geometry_train,0]],axis=0)
    seed_everything(seed)
    model=CenteredPhysicalGate(anchor,fit,variant=="physical",scale,
                               spec["rho_gain"],spec["pi_gain"],target_sd).to(device).float()
    params=[p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params)!=config["trainable_gate_parameters"]:
        raise ValueError("centered gate parameter count mismatch")
    opt=torch.optim.AdamW(params,lr=config["learning_rate"],weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,T_max=config["epochs"],eta_min=1e-5)
    xt=torch.as_tensor(xtrain,device=device)
    yt=torch.as_tensor(ytrain,device=device)
    xv=torch.as_tensor(xval,device=device)
    yv=torch.as_tensor(yval,device=device)
    pred_scale=.1/max(anchor_metrics["validation_mse"],1e-12)
    for epoch in range(config["epochs"]):
        model.train()
        order=order_for(seed,epoch,len(xt),"centered_physical_stress_v1")
        for start in range(0,len(order),config["batch_size"]):
            ids=order[start:start+config["batch_size"]]
            prediction=model(xt[ids])
            loss=pred_scale*(prediction-yt[ids]).square().mean()
            if not torch.isfinite(loss):raise ValueError("nonfinite centered gate loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.0)
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        val_mse=float((model(xv)-yv).square().mean().cpu())
        model(torch.as_tensor(xgeo[geometry_val],device=device),return_diagnostics=True)
        diag=model.last
        ratios=diag["layer_ratios"].cpu().numpy().tolist()
        descriptor_rmse={
            "rho":float((diag["rho"]-torch.as_tensor(rho[geometry_val],dtype=torch.float32,device=device)).square().mean().sqrt().cpu()),
            "pi":float((diag["pi"]-torch.as_tensor(pi[geometry_val],dtype=torch.float32,device=device)).square().mean().sqrt().cpu())}
    folder=output/system/f"scale_{scale:g}"/variant/str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    checkpoint=folder/"checkpoint.pt"
    torch.save(model.cpu().state_dict(),checkpoint)
    result={"protocol":config["protocol"],"system":system,
            "activation":spec["activation"],"variant":variant,
            "seed":seed,"scale":scale,"rho_gain":spec["rho_gain"],
            "pi_gain":spec["pi_gain"],"validation_mse":val_mse,
            "anchor_validation_mse":anchor_metrics["validation_mse"],
            "feature_kind":feature_name,"controller_gamma":fit["gamma"],
            "controller_ridge":fit["ridge"],"controller_rmse":descriptor_rmse,
            "modulation_gate_rms_ratios":ratios,
            "static_gate_norm":float(model.static_gate.detach().norm()),
            "rho_gate_norm":float(model.rho_gate.detach().norm()),
            "pi_gate_norm":float(model.pi_gate.detach().norm()),
            "active_parameter_count":sum(p.numel() for p in params),
            "test_access":False,
            "sources":{"config":sha(config_path),"dataset":sha(dataset_path),
                       "targets":sha(target_path),"anchor":sha(anchor_path),
                       "checkpoint":sha(checkpoint),"trainer":sha(Path(__file__))}}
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
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    result=train(a.root.resolve(),a.out.resolve(),a.system,a.variant,a.seed,a.scale,a.device)
    print(json.dumps({k:result[k] for k in ("system","scale","variant","seed",
                                           "validation_mse","rho_gate_norm",
                                           "pi_gate_norm")},indent=2))


if __name__=="__main__":main()
