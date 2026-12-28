"""Validation-only strong-source stratum for the matched Heat experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.local_physics_attribution import ExactLocalAnchorAdapter, load_assets


def audit(root):
    system="nonlinear_heat_fem"
    data=np.load(root/"data_store/processed"/system/"dataset.npz",allow_pickle=False)
    train_ids=data["train"].astype(int)
    val_ids=data["val"].astype(int)
    score=np.abs(data["q"][:,:2]).sum(axis=1)
    threshold=float(np.quantile(score[train_ids],.75))
    mask=score[val_ids]>=threshold
    x=(data["q"][val_ids]-data["q_mean"])/data["q_scale"]
    y=(data["z"][val_ids]-data["z_mean"])/data["z_scale"]
    runs=root/"Rebuttal/ga_nar_rebuttal/rebuttal_runs/LRKZ_HEAT_GAIN_NORM_VALIDATION_V2"
    rows=[]
    for seed in (0,1,2):
        for variant in ("physical","prediction_only"):
            _,_,_,_,_,projector,_,_,anchor,_,_=load_assets(system,"relu",seed)
            folder=runs/system/"relu"/variant/str(seed)
            metrics=json.loads((folder/"metrics.json").read_text())
            model=ExactLocalAnchorAdapter(anchor,projector,
                                          learnable_layer_gain=True).float().eval()
            state=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
            model.load_state_dict(state["state_dict"],strict=True)
            with torch.no_grad():
                pred=model(torch.as_tensor(x,dtype=torch.float32)).numpy()
            error=np.mean((pred-y)**2,axis=1)
            rows.append({"variant":variant,"seed":seed,
                         "all_validation_mse":float(error.mean()),
                         "strong_source_validation_mse":float(error[mask].mean()),
                         "weak_source_validation_mse":float(error[~mask].mean()),
                         "checkpoint_val_mse":metrics["val_mse"]})
    return {"threshold_from_training_inputs":threshold,
            "strong_source_validation_count":int(mask.sum()),
            "rule":"abs(q0)+abs(q1) >= training 75th percentile",
            "rows":rows}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=audit(a.root.resolve())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
