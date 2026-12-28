from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,torch
from ..data import load_dataset
from ..models import ActivationBaseline,ActivationGANRLW
from .paired_activation_experiment import _inputs

def predict(model,x,device):
    model=model.double().eval().to(device);out=[]
    with torch.no_grad():
        for i in range(0,len(x),256):out.append(model(torch.tensor(x[i:i+256],dtype=torch.float64,device=device)).cpu().numpy())
    return np.concatenate(out)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--system',required=True);ap.add_argument('--activation',required=True);ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();torch.set_num_threads(4)
    b=load_dataset(a.system);xtr,xv,xt,xg,rho,pi,ytr,yv,yt,P=_inputs(a.system,b);d=xtr.shape[1];m=ytr.shape[1]
    base=ActivationBaseline(d,m,a.activation);ga=ActivationGANRLW(d,m,P,a.activation)
    bp=Path('optimization_outputs/paired_activation_v2/selection')/a.system/a.activation/'baseline'/'O03'/str(a.seed)/'checkpoint.pt'
    gp=Path('optimization_outputs/paired_activation_v5/final')/a.system/a.activation/'ga_nar_lw'/'O20'/str(a.seed)/'checkpoint.pt'
    base.load_state_dict(torch.load(bp,map_location='cpu',weights_only=True));ga.load_state_dict(torch.load(gp,map_location='cpu',weights_only=True));dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bv=predict(base,xv,dev);gv=predict(ga,xv,dev);delta=gv-bv;target=yv-bv;den=float(np.sum(delta*delta));raw=float(np.sum(delta*target)/den) if den>0 else 0.;alpha=float(np.clip(raw,0.,1.));grid=np.linspace(0,1,101);loss=[float(np.mean((bv+t*delta-yv)**2)) for t in grid];ag=float(grid[int(np.argmin(loss))]);alpha=ag
    bt=predict(base,xt,dev);gt=predict(ga,xt,dev);pred=bt+alpha*(gt-bt);row={'system':a.system,'activation':a.activation,'seed':a.seed,'alpha':alpha,'validation_mse':min(loss),'baseline_test_mse':float(np.mean((bt-yt)**2)),'ga_test_mse':float(np.mean((gt-yt)**2)),'calibrated_test_mse':float(np.mean((pred-yt)**2)),'protocol':'ganar-paired-residual-calibration-v1','test_access_during_alpha_selection':False}
    out=Path('optimization_outputs/paired_activation_calibrated')/a.system/a.activation/str(a.seed);out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(row,indent=2));print(json.dumps(row,indent=2))
if __name__=='__main__':main()
