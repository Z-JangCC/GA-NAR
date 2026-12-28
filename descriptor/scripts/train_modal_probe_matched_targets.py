"""Matched-target learned modal-probe experiment (no target/probe mismatch)."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from implicit_surrogate.ga_nrl import build_mode_capacity_targets,fit_modal_probe_router,evaluate_allocation_router,make_train_validation_indices
SEEDS={'synthetic':2025,'ieee118_rich':4321,'coupled_duffing':6101,'allen_cahn_2d':6102,'shallow_water_2d':6103}
def main(root,output):
 rootp=Path(root);rows=[]
 for idx,(b,s) in enumerate(SEEDS.items()):
  g=np.load(rootp/'matched_probe_geometry'/b/'local_geometry.npz');B=g['B'];valid=g['valid_centers'].astype(bool);B=B[valid];d=B.shape[1];a=np.load(rootp/'artifacts'/f'{b}_allocation_target.npz');rank=a['basis'].shape[1];mean_strength=float(json.loads((rootp/'artifacts'/f'{b}_allocation_target.npz.metadata.json').read_text())['mean_strength']);G=B.mean(0);eig,U=np.linalg.eigh((G+G.T)/2);U=U[:,::-1][:,:rank];target=build_mode_capacity_targets(B,U,mean_strength=mean_strength);total=np.trace(B,axis1=1,axis2=2);modes=np.einsum('ir,nab,br->nr',U,B,U);comp=np.maximum(total-modes.sum(1),0);sketch=np.c_[modes,comp,total];tr,va=make_train_validation_indices(len(B),seed=17000+s+idx);scale=sketch[tr].mean(0,keepdims=True)+1e-12;x=(np.maximum(sketch,0)/scale).astype(np.float32);y=target.weights.astype(np.float32)
  modes=target.mode_strengths; comp=target.complement_strength; total=target.total_strength
  # Use only measured probe energies. A single train-only scalar scale keeps
  # relative mode energies intact; target mode_fractions are never inputs.
  probe_scale=float(np.mean(total[tr]))+1e-12
  total_feature=np.log1p(total/probe_scale)
  x=np.c_[np.maximum(np.c_[modes,comp]/probe_scale,0.0),total_feature].astype(np.float32)
  for seed in (0,1,2):
   fit=fit_modal_probe_router(x,y,seed=seed,split_indices=(tr,va));m=evaluate_allocation_router(fit.router,x[va],y[va]);rows.append({'benchmark':b,'seed':seed,'method':'learned_modal_probe_router_matched_target','allocation_mse':m['mse'],'capacity_mse':m['capacity_mse'],'mode_fraction_mse':m['mode_fraction_mse'],'mode_fraction_r2':m['mode_fraction_r2'],'mode_fraction_mean_correlation':m['mode_fraction_mean_correlation']})
 out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for b in SEEDS:
  q=[r for r in rows if r['benchmark']==b];print(b,*(f'{np.mean([float(r[k]) for r in q]):.8g}' for k in ('allocation_mse','mode_fraction_mse','mode_fraction_r2')),sep=',')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='results/ga_nrl_five/modal_probe_matched_targets.csv');a=p.parse_args();main(a.root,a.output)
