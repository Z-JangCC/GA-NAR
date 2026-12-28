"""Matched residual-aligned local gate continuation from a frozen IEEE mean model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.training.trainer import order_for,seed_everything
from rebuttal.centered_v99_gate_v1 import CenteredV99Gate
from rebuttal.kernel_local_gate_v1 import feature_basis,fit_physical_kernel
from rebuttal.model_v69 import CalibratedGANR


def sha(path:Path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root:Path,output:Path,variant:str,seed:int,scale:float,
        epochs:int,device:str)->dict:
    config_path=root/"configs/centered_ieee_mean_anchor_v1.json"
    config=json.loads(config_path.read_text())
    if (config["protocol"]!="CENTERED_IEEE_MEAN_ANCHOR_V1" or
            config["status"]!="VALIDATION_ONLY_BEFORE_FRESH_HOLDOUT" or
            variant not in config["variants"] or seed not in config["seeds"] or
            scale not in config["adapter_scales"] or epochs not in config["adapter_epochs"] or
            not config["base_predictor_frozen"] or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("IEEE centered mean-anchor protocol mismatch")
    dataset_path=root/"data_store/processed/ieee118_acpf_v2/dataset.npz"
    bank_path=root/"rebuttal_runs/LRKZ_EXACT_TRACE_TARGETS_V97/ieee118_acpf/targets.npz"
    with np.load(dataset_path,allow_pickle=False) as data:
        q,z=data["q"],data["z"]
        train,val,test=(data[k].astype(int) for k in ("train","val","test"))
        qmean,qscale,zmean,zscale=(data[k] for k in
                                   ("q_mean","q_scale","z_mean","z_scale"))
    with np.load(bank_path,allow_pickle=False) as bank:
        indices=bank["center_indices"].astype(int)
        projector=bank["projectors"][0]
        rho,pi=bank["rho"],bank["pi"][0]
        if not np.array_equal(q[indices],bank["centers"]):
            raise ValueError("exact geometry source misaligned")
    if not np.isin(indices,train).all() or np.intersect1d(indices,val).size or np.intersect1d(indices,test).size:
        raise ValueError("exact geometry leakage")
    base_folder=root/"rebuttal_runs/LOCAL_MEAN_MATCHED_V1/ieee118_acpf/relu/physical_mean"/str(seed)
    base_metric=json.loads((base_folder/"metrics.json").read_text())
    base_checkpoint=base_folder/"checkpoint.pt"
    if base_metric["sources"]["checkpoint"]!=sha(base_checkpoint):
        raise ValueError("frozen mean-base checkpoint changed")
    base=CalibratedGANR(99,180,projector,"relu",adapter_scale=.1,
                        allocation_temperature=1.0)
    base.load_state_dict(torch.load(base_checkpoint,map_location="cpu",weights_only=True)["state_dict"])
    x=((q-qmean)/qscale).astype(np.float32)
    y=((z-zmean)/zscale).astype(np.float32)
    split=np.random.default_rng(2026119101+seed).permutation(len(indices))
    geotrain,geoval=split[:int(.8*len(split))],split[int(.8*len(split)):]
    basis,absolute=feature_basis(projector,"ieee118_acpf")
    fit=fit_physical_kernel(x[indices],rho,pi,geotrain,geoval,basis,absolute)
    target_sd=np.std(np.c_[rho[geotrain],pi[geotrain,0]],axis=0)
    seed_everything(seed)
    model=CenteredV99Gate(base,fit,variant=="physical",scale,target_sd).to(device).float()
    parameters=[p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in parameters)!=config["extra_gate_parameters"]:
        raise ValueError("unexpected centered IEEE gate capacity")
    optimizer=torch.optim.AdamW(parameters,lr=config["adapter_learning_rate"],weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=1e-5)
    xt=torch.as_tensor(x[train],device=device)
    yt=torch.as_tensor(y[train],device=device)
    xv=torch.as_tensor(x[val],device=device)
    yv=torch.as_tensor(y[val],device=device)
    prediction_scale=.1/max(base_metric["validation_mse"],1e-12)
    for epoch in range(epochs):
        model.train()
        order=order_for(seed,epoch,len(train),"centered_ieee_v99_adapter_v1")
        for start in range(0,len(order),config["adapter_batch_size"]):
            ids=order[start:start+config["adapter_batch_size"]]
            prediction=model(xt[ids])
            loss=prediction_scale*(prediction-yt[ids]).square().mean()
            if not torch.isfinite(loss):raise ValueError("nonfinite IEEE centered loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.0)
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        val_mse=float((model(xv)-yv).square().mean().cpu())
        model(torch.as_tensor(x[indices[geoval]],device=device),return_diagnostics=True)
        ratios=model.last["layer_ratios"].cpu().numpy().tolist()
        descriptor_rmse={
            "rho":float((model.last["rho"]-torch.as_tensor(rho[geoval],dtype=torch.float32,device=device)).square().mean().sqrt().cpu()),
            "pi":float((model.last["pi"]-torch.as_tensor(pi[geoval],dtype=torch.float32,device=device)).square().mean().sqrt().cpu())}
    folder=output/f"scale_{scale:g}"/f"epochs_{epochs}"/variant/str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    checkpoint=folder/"checkpoint.pt"
    torch.save(model.cpu().state_dict(),checkpoint)
    result={"protocol":config["protocol"],"variant":variant,"seed":seed,
            "scale":scale,"epochs":epochs,"validation_mse":val_mse,
            "base_validation_mse":base_metric["validation_mse"],
            "controller_geometry_rmse":descriptor_rmse,
            "controller_gamma":fit["gamma"],"controller_ridge":fit["ridge"],
            "modulation_gate_rms_ratios":ratios,
            "static_gate_norm":float(model.static_gate.detach().norm()),
            "rho_gate_norm":float(model.rho_gate.detach().norm()),
            "pi_gate_norm":float(model.pi_gate.detach().norm()),
            "trainable_parameter_count":sum(p.numel() for p in parameters),
            "test_access":False,
            "sources":{"config":sha(config_path),"dataset":sha(dataset_path),
                       "exact_bank":sha(bank_path),"base_checkpoint":sha(base_checkpoint),
                       "checkpoint":sha(checkpoint),"trainer":sha(Path(__file__))}}
    (folder/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--variant",required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--scale",type=float,required=True)
    p.add_argument("--epochs",type=int,required=True)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    result=run(a.root.resolve(),a.out.resolve(),a.variant,a.seed,a.scale,a.epochs,a.device)
    print(json.dumps({k:result[k] for k in
                      ("variant","seed","scale","epochs","validation_mse",
                       "rho_gate_norm","pi_gate_norm")},indent=2))


if __name__=="__main__":main()
