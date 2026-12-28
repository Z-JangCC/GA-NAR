"""Run the two registered P1 comparator variants under final O03 training."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, torch
from ..data import load_dataset, load_geometry_targets
from ..models import GANRUniformDepth, GANRPreBackbone
from ..training import initialize_registered, cast_evaluation_model_fp64
from ..training.optimization import train_optimization_candidate

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--method',choices=['uniformdepth','prebackbone'],required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--epochs',type=int,default=400); a=ap.parse_args()
    b=load_dataset('ieee118_acpf'); tr,va,te=b.split['train'],b.split['val'],b.split['test']; xtr=b.x[tr]; xv=b.x[va]; xt=b.x[te]; ytr=b.y[tr]; yv=b.y[va]; yt=b.y[te]
    xg,rho,pi,_=load_geometry_targets('ieee118_acpf'); meta=json.loads((Path('data_store/geometry/ieee118_acpf')/'geometry.json').read_text()); P=np.asarray(meta['projector'])
    cls=GANRUniformDepth if a.method=='uniformdepth' else GANRPreBackbone
    m=initialize_registered(cls(xtr.shape[1],ytr.shape[1],P)); m,st=train_optimization_candidate(m,'O03',xtr,ytr,xv,yv,xg,rho,pi,seed=a.seed,epochs=a.epochs,use_int=True,use_alloc=True)
    m=cast_evaluation_model_fp64(m); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m.to(dev).eval()
    with torch.no_grad(): pred=m(torch.tensor(xt,dtype=torch.float64,device=dev)).cpu().numpy()
    row={'system':'ieee118_acpf','method':a.method,'seed':a.seed,'mse_std':float(np.mean((pred-yt)**2)),'best_val':float(st['best_val']),'final_comparator_protocol':'ganar-final-p1-comparator-v1','train':st}
    out=Path('optimization_outputs/final_comparators/ieee118_acpf')/a.method/str(a.seed);out.mkdir(parents=True,exist_ok=True);torch.save(m.state_dict(),out/'checkpoint.pt');(out/'metrics.json').write_text(json.dumps(row,indent=2,default=str));print(json.dumps({k:v for k,v in row.items() if k!='train'},indent=2))
if __name__=='__main__': main()
