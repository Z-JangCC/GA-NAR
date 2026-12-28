from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np,torch
from ..data import load_dataset,load_geometry_targets
from ..systems import Kuramoto64
from ..models import GeometryAdaptiveNonlinearRepresentation
from ..training import initialize_registered,cast_evaluation_model_fp64
from ..training.optimization import train_optimization_candidate
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--candidate',default='O03'); a=ap.parse_args(); b=load_dataset('kuramoto64'); s=Kuramoto64(); tr,va,te=b.split['train'],b.split['val'],b.split['test']; feature=lambda q:np.asarray([s.linear_response_feature(v) for v in q]); ftr=feature(b.q[tr]); mu=ftr.mean(0); sd=np.where(ftr.std(0)>0,ftr.std(0),1.); xtr=np.c_[b.x[tr],(ftr-mu)/sd]; xv=np.c_[b.x[va],(feature(b.q[va])-mu)/sd]; xt=np.c_[b.x[te],(feature(b.q[te])-mu)/sd]; _,rho,pi,_=load_geometry_targets('kuramoto64'); qg=np.load('data_store/geometry/kuramoto64/geometry.npz')['centers']; xg=np.c_[b.q_stats.transform(qg),(feature(qg)-mu)/sd]; meta=json.loads(Path('data_store/geometry/kuramoto64/geometry.json').read_text()); P=np.asarray(meta['projector']); Paug=np.zeros((126,126)); Paug[:63,:63]=P; Paug[63:,63:]=P; out=[]
    for seed in (0,1,2):
        m=initialize_registered(GeometryAdaptiveNonlinearRepresentation(126,63,Paug)); m,st=train_optimization_candidate(m,a.candidate,xtr,b.y[tr],xv,b.y[va],xg,rho,pi,seed=seed,epochs=400); m=cast_evaluation_model_fp64(m); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m.to(dev).eval()
        with torch.no_grad(): pred=m(torch.tensor(xt,dtype=torch.float64,device=dev)).cpu().numpy()
        row={'system':'kuramoto64','model':'GA-NAR-Preconditioned-'+a.candidate,'seed':seed,'mse_std':float(np.mean((pred-b.y[te])**2)),'best_val':st['best_val'],'feature_hash':hashlib.sha256(np.ascontiguousarray(ftr).tobytes()).hexdigest()}; out.append(row); p=Path('optimization_outputs/system_final/kuramoto64')/a.candidate/'ganar_preconditioned'/str(seed); p.mkdir(parents=True,exist_ok=True); (p/'metrics.json').write_text(json.dumps(row,indent=2)); torch.save(m.state_dict(),p/'checkpoint.pt')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
