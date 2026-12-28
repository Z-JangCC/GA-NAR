from __future__ import annotations
import json
from pathlib import Path
import numpy as np, torch
from scipy.sparse.linalg import splu
from ..data import load_dataset,load_geometry_targets
from ..systems import NonlinearHeatFEM
from ..models import GeometryAdaptiveNonlinearRepresentation
from ..training import train_model,initialize_registered,cast_evaluation_model_fp64
def main():
    b=load_dataset('nonlinear_heat_fem'); s=NonlinearHeatFEM(); K=s.jacobian_state(np.zeros(529),np.zeros(16)).tocsc(); lu=splu(K); Jq=s.jacobian_parameter(np.zeros(529),np.zeros(16)); base=-s.residual(np.zeros(529),np.zeros(16))
    def feat(q): return lu.solve((base[:,None]-Jq@np.asarray(q).T)).T
    tr,va,te=b.split['train'],b.split['val'],b.split['test']; ftr=feat(b.q[tr]); fva=feat(b.q[va]); fte=feat(b.q[te]); mu=ftr.mean(0); sd=np.where(ftr.std(0)>0,ftr.std(0),1.); xtr=np.c_[b.x[tr],(ftr-mu)/sd]; xv=np.c_[b.x[va],(fva-mu)/sd]; xt=np.c_[b.x[te],(fte-mu)/sd]; G=np.load('data_store/geometry/nonlinear_heat_fem/geometry.npz');qg=G['centers'];fg=feat(qg);xg=np.c_[b.q_stats.transform(qg),(fg-mu)/sd]; meta=json.loads(Path('data_store/geometry/nonlinear_heat_fem/geometry.json').read_text());P=np.asarray(meta['projector']);Paug=np.zeros((545,545));Paug[:16,:16]=P;Paug[16:,16:]=np.eye(529)
    out=[]
    for seed in (0,1,2):
        m=GeometryAdaptiveNonlinearRepresentation(545,529,Paug); m=initialize_registered(m); st=train_model(m,xtr,b.y[tr],xv,b.y[va],epochs=400,seed=seed,x_geometry=xg); m=cast_evaluation_model_fp64(m); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m.to(dev).eval();
        with torch.no_grad(): pred=m(torch.tensor(xt,dtype=torch.float64,device=dev)).cpu().numpy()
        mse=float(np.mean((pred-b.y[te])**2)); row={'system':'nonlinear_heat_fem','model':'GA-NAR-Preconditioned','seed':seed,'mse_std':mse,'best_val':st['best_val'],'train':st}; out.append(row); p=Path('optimization_outputs/system_final/nonlinear_heat_fem/O13/ganar_preconditioned')/str(seed); p.mkdir(parents=True,exist_ok=True); (p/'metrics.json').write_text(json.dumps(row,indent=2,default=str)); torch.save(m.state_dict(),p/'checkpoint.pt')
    print(json.dumps(out,indent=2,default=str))
if __name__=='__main__':main()
