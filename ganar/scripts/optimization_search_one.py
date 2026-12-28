from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,torch
from ..data import load_dataset,load_geometry_targets
from ..models import GeometryAdaptiveNonlinearRepresentation
from ..training.optimization import train_optimization_candidate
def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--system',default='ieee118_acpf');p.add_argument('--epochs',type=int,default=400);a=p.parse_args(); b=load_dataset(a.system); xtr,ytr,_,_=b.split_arrays('train');xv,yv,_,_=b.split_arrays('val');xg,rho,pi,_=load_geometry_targets(a.system); meta=json.loads((Path('data_store/geometry')/a.system/'geometry.json').read_text()); model=GeometryAdaptiveNonlinearRepresentation(xtr.shape[1],ytr.shape[1],np.asarray(meta['projector'])); model,train=train_optimization_candidate(model,a.candidate,xtr,ytr,xv,yv,xg,rho,pi,seed=a.seed,epochs=a.epochs); out=Path('optimization_outputs/system_search')/a.system/a.candidate/str(a.seed);out.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),out/'checkpoint.pt');(out/'metrics.json').write_text(json.dumps(train,indent=2,default=str)); print(json.dumps(train,indent=2,default=str))
if __name__=='__main__':main()
