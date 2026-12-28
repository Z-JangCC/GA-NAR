from __future__ import annotations
import json
from pathlib import Path
import numpy as np,torch
from scipy.sparse.linalg import splu
from ..data import load_dataset
from ..systems import NonlinearHeatFEM
from ..models import GeometryAdaptiveNonlinearRepresentation,ResidualGeometryAdaptiveNAR
from ..training import train_model,initialize_registered,cast_evaluation_model_fp64
def main():
 b=load_dataset('nonlinear_heat_fem');s=NonlinearHeatFEM();K=s.jacobian_state(np.zeros(529),np.zeros(16)).tocsc();lu=splu(K);Jq=s.jacobian_parameter(np.zeros(529),np.zeros(16));base=-s.residual(np.zeros(529),np.zeros(16));feat=lambda q:lu.solve((base[:,None]-Jq@np.asarray(q).T)).T
 tr,va,te=b.split['train'],b.split['val'],b.split['test'];ftr=feat(b.q[tr]);mu=ftr.mean(0);_,_,Vt=np.linalg.svd(ftr-mu,full_matrices=False);U=Vt[:16];proj=lambda f:(f-mu)@U.T;ptr=proj(ftr);pva=proj(feat(b.q[va]));pte=proj(feat(b.q[te]));sd=np.where(ptr.std(0)>0,ptr.std(0),1.);xtr=np.c_[b.x[tr],ptr/sd];xv=np.c_[b.x[va],pva/sd];xt=np.c_[b.x[te],pte/sd];g=np.load('data_store/geometry/nonlinear_heat_fem/geometry.npz');qg=g['centers'];pg=proj(feat(qg));xg=np.c_[b.q_stats.transform(qg),pg/sd];meta=json.loads(Path('data_store/geometry/nonlinear_heat_fem/geometry.json').read_text());P=np.asarray(meta['projector']);Paug=np.zeros((32,32));Paug[:16,:16]=P;Paug[16:,16:]=np.eye(16);out=[]
 for seed in (0,1,2):
  m=initialize_registered(ResidualGeometryAdaptiveNAR(32,529,Paug)); m.zero_residual(); st=train_model(m,xtr,b.z_stats.transform(b.z[tr]),xv,b.z_stats.transform(b.z[va]),epochs=400,seed=seed,x_geometry=xg,rho_target=np.asarray(meta['rho']),pi_target=np.asarray(meta['allocation'])); m=cast_evaluation_model_fp64(m); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m.to(dev).eval()
  with torch.no_grad(): pred=m(torch.tensor(xt,dtype=torch.float64,device=dev)).cpu().numpy()
  row={'system':'nonlinear_heat_fem','model':'GA-NAR-Residual-Preconditioned-LowRank','seed':seed,'mse_std':float(np.mean((pred-b.z_stats.transform(b.z[te]))**2)),'best_val':st['best_val'],'rank_feature':16}; out.append(row); p=Path('optimization_outputs/system_final/nonlinear_heat_fem/O15/ganar_residual_lowrank')/str(seed); p.mkdir(parents=True,exist_ok=True); (p/'metrics.json').write_text(json.dumps(row,indent=2)); torch.save(m.state_dict(),p/'checkpoint.pt')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
