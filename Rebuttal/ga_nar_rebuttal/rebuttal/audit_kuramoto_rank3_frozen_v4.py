"""Frozen pointwise control interventions for rank-3 Kuramoto adapter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.local_physics_attribution import ExactLocalAnchorAdapter, load_assets


def run(root, fresh_vectors, out):
    system="kuramoto64"
    bank=root/"Rebuttal/ga_nar_rebuttal/rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26/kuramoto64/targets.npz"
    models=root/"Rebuttal/ga_nar_rebuttal/rebuttal_runs/LRKZ_KURAMOTO_SILU_STATE_RANK3_VALIDATION_V4"
    with np.load(fresh_vectors,allow_pickle=False) as vectors:
        q=vectors["q"]
        y=vectors["y"]
    raw=np.load(root/"data_store/processed"/system/"dataset.npz",allow_pickle=False)
    x=torch.as_tensor((q-raw["q_mean"])/raw["q_scale"],dtype=torch.float64)
    with np.load(bank,allow_pickle=False) as descriptor_bank:
        train=np.arange(len(descriptor_bank["rho"]))%4!=0
        rho_mean=float(descriptor_bank["rho"][train].mean())
        pi_mean=np.asarray(descriptor_bank["pi"][train].mean(axis=0))
    rows=[]
    for seed in (0,1,2):
        _,_,_,_,_,projector,_,_,anchor,_,_=load_assets(system,"silu",seed,bank)
        model=ExactLocalAnchorAdapter(anchor,projector,scale=.02,
                                      descriptor_input="anchor_state").double().eval()
        path=models/system/"silu/physical"/str(seed)/"checkpoint.pt"
        state=torch.load(path,map_location="cpu",weights_only=True)["state_dict"]
        model.load_state_dict(state,strict=True)
        with torch.no_grad():
            natural=model(x).numpy()
            rho=model.last["rho"].clone()
            pi=model.last["pi"].clone()
            shuffled=model(x,rho_override=rho.roll(1),pi_override=pi.roll(1,0)).numpy()
            means=model(x,rho_override=torch.full_like(rho,rho_mean),
                        pi_override=torch.as_tensor(pi_mean,dtype=x.dtype).expand_as(pi)).numpy()
            rho_only=model(x,rho_override=rho,
                           pi_override=torch.as_tensor(pi_mean,dtype=x.dtype).expand_as(pi)).numpy()
            pi_only=model(x,rho_override=torch.full_like(rho,rho_mean),pi_override=pi).numpy()
        rows.append({"seed":seed,"natural_mse":float(np.mean((natural-y)**2)),
                     "sample_shuffled_mse":float(np.mean((shuffled-y)**2)),
                     "physical_mean_mse":float(np.mean((means-y)**2)),
                     "rho_only_mse":float(np.mean((rho_only-y)**2)),
                     "pi_only_mse":float(np.mean((pi_only-y)**2)),
                     "rho_output_sd":float(rho.std()),
                     "pi_dominant_output_sd":float(pi[:,0].std())})
    result={"fresh_vectors":str(fresh_vectors),"rows":rows,
            "natural_wins_vs_sample_shuffle":sum(r["natural_mse"]<r["sample_shuffled_mse"] for r in rows),
            "natural_wins_vs_physical_mean":sum(r["natural_mse"]<r["physical_mean_mse"] for r in rows)}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--fresh-vectors",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.root.resolve(),a.fresh_vectors.resolve(),a.out.resolve()),indent=2))


if __name__=="__main__":main()
