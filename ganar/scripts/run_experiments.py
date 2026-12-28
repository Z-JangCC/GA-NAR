from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np, torch
from ..data import build_dataset,load_dataset
from ..models import ParameterMatchedSwiGLU,ParameterMatchedReLU,GeometryAdaptiveNonlinearRepresentation,FourierNeuralOperatorBaseline
from ..training import train_model
def run(system,quick=True,epochs=2):
    b=build_dataset(system,quick=quick); xtr,ytr,_,_=b.split_arrays("train"); xv,yv,_,_=b.split_arrays("val"); xt,yt,_,_=b.split_arrays("test"); d,m=xtr.shape[1],ytr.shape[1]; P=np.eye(d)
    models={"pm_swiglu":ParameterMatchedSwiGLU(d,m),"pm_relu":ParameterMatchedReLU(d,m),"ganar":GeometryAdaptiveNonlinearRepresentation(d,m,P)}
    if system=="nonlinear_heat_fem":models["fno"]=FourierNeuralOperatorBaseline(d,m)
    rows=[]
    for name,model in models.items():
        for seed in [0,1,2]:
            st=train_model(model,xtr,ytr,xv,yv,epochs=epochs,seed=seed); model.eval();
            with torch.no_grad(): pred=model(torch.as_tensor(xt,dtype=torch.float32)); mse=float(torch.mean((pred-torch.as_tensor(yt,dtype=torch.float32))**2))
            row={"system":system,"experiment":"quick_registered","model":name,"seed":seed,"mse_std":mse,"best_val":st["best_val"],"wall_time":st["wall_time"],"status":"completed"}; rows.append(row); out=Path("outputs")/system/name/str(seed); out.mkdir(parents=True,exist_ok=True); (out/"metrics.json").write_text(json.dumps(row,indent=2))
    return rows
def main():
    p=argparse.ArgumentParser(); p.add_argument("--epochs",type=int,default=2); p.add_argument("--quick",action="store_true"); p.add_argument("--full",action="store_true"); a=p.parse_args(); rows=[]
    systems=["ieee118_acpf","kuramoto64","nonlinear_heat_fem"] if a.full else ["quartic","ieee118_acpf","kuramoto64","nonlinear_heat_fem"]
    for s in systems: rows+=run(s,quick=not a.full,epochs=a.epochs)
    Path("outputs/all_runs.json").write_text(json.dumps(rows,indent=2)); return rows
if __name__=="__main__": main()
