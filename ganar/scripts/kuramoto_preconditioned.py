from __future__ import annotations
import json
from pathlib import Path
import numpy as np, torch
from ..data import load_dataset,load_geometry_targets
from ..systems import Kuramoto64
from ..models import ResidualGeometryAdaptiveNAR
from ..training import train_model,initialize_registered,cast_evaluation_model_fp64

def main():
    b=load_dataset('kuramoto64'); s=Kuramoto64(); tr,va,te=b.split['train'],b.split['val'],b.split['test']
    def feature(q): return np.asarray([s.linear_response_feature(v) for v in q])
    ftr=feature(b.q[tr]); fva=feature(b.q[va]); fte=feature(b.q[te]); mu=ftr.mean(0); sd=np.where(ftr.std(0)>0,ftr.std(0),1.)
    xtr=np.c_[b.x[tr],(ftr-mu)/sd]; xv=np.c_[b.x[va],(fva-mu)/sd]; xt=np.c_[b.x[te],(fte-mu)/sd]
    gx,rho,pi,gi=load_geometry_targets('kuramoto64'); gq=np.load('data_store/geometry/kuramoto64/geometry.npz')['centers']; fg=feature(gq); xg=np.c_[b.q_stats.transform(gq),(fg-mu)/sd]
    meta=json.loads(Path('data_store/geometry/kuramoto64/geometry.json').read_text()); P=np.asarray(meta['projector']); Paug=np.zeros((126,126)); Paug[:63,:63]=P; Paug[63:,63:]=P
    out=[]
    for seed in (0,1,2):
        model=ResidualGeometryAdaptiveNAR(126,63,Paug); model=initialize_registered(model); model.zero_residual(); st=train_model(model,xtr,b.y[tr],xv,b.y[va],epochs=400,seed=seed,x_geometry=xg,rho_target=rho,pi_target=pi); model=cast_evaluation_model_fp64(model); model.eval(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(device)
        with torch.no_grad(): pred=model(torch.as_tensor(xt,dtype=torch.float64,device=device)).cpu().numpy()
        mse=float(np.mean((pred-b.y[te])**2)); row={'system':'kuramoto64','model':'GA-NAR-Residual-Preconditioned','seed':seed,'mse_std':mse,'best_val':st['best_val'],'train':st,'parameter_count':sum(p.numel() for p in model.parameters())};out.append(row);p=Path('optimization_outputs/system_final/kuramoto64/O16/ganar_residual_preconditioned')/str(seed);p.mkdir(parents=True,exist_ok=True);(p/'metrics.json').write_text(json.dumps(row,indent=2,default=str));torch.save(model.state_dict(),p/'checkpoint.pt')
    print(json.dumps(out,indent=2,default=str))
if __name__=='__main__': main()
