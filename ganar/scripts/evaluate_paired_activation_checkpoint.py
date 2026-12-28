from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
from ..data import load_dataset
from ..models import ActivationBaseline, ActivationGANRLW
from .paired_activation_experiment import _inputs

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--system',required=True,choices=['ieee118_acpf','kuramoto64','nonlinear_heat_fem']);ap.add_argument('--activation',required=True,choices=['relu','gelu','silu','swiglu']);ap.add_argument('--method',required=True,choices=['baseline','ga_nar_lw']);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--candidate',default='O03');ap.add_argument('--root',default='optimization_outputs/paired_activation');a=ap.parse_args()
    b=load_dataset(a.system); xtr,xv,xt,xg,rho,pi,ytr,yv,yt,P=_inputs(a.system,b);d=xtr.shape[1];m=ytr.shape[1]
    model=ActivationBaseline(d,m,a.activation) if a.method=='baseline' else ActivationGANRLW(d,m,P,a.activation)
    source_method = 'baseline' if a.method=='baseline' else 'ga_nar_lw'
    source_candidate = 'O03' if a.method=='baseline' else a.candidate
    src=Path(a.root)/'selection'/a.system/a.activation/source_method/source_candidate/str(a.seed)/'checkpoint.pt'
    model.load_state_dict(torch.load(src,map_location='cpu',weights_only=True));model=model.double().eval();dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model.to(dev)
    with torch.no_grad(): pred=model(torch.tensor(xt,dtype=torch.float64,device=dev)).cpu().numpy()
    row={'system':a.system,'activation':a.activation,'method':a.method,'candidate':a.candidate,'seed':a.seed,'mse_std':float(np.mean((pred-yt)**2)),'selected_checkpoint':str(src),'protocol':'ganar-paired-activation-v1'}
    out=Path(a.root)/'final'/a.system/a.activation/a.method/str(a.seed);out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(row,indent=2));print(json.dumps(row,indent=2))
if __name__=='__main__':main()
