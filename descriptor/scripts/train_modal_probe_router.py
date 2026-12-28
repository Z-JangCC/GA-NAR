"""Train the learned modal-probe GA-NRL router on matched geometry artifacts.

The input is a compact active sketch: curvature energies measured along the
frozen global modes, plus complement and total energy.  Unlike the analytic
cache ceiling, this path learns the nonlinear calibration from the sketch to
the conserved allocation target.
"""
from __future__ import annotations
import argparse,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from implicit_surrogate.ga_nrl import evaluate_allocation_router,fit_best_fraction_router,make_train_validation_indices
SEEDS={'synthetic':2025,'ieee118_rich':4321,'coupled_duffing':6101,'allen_cahn_2d':6102,'shallow_water_2d':6103}
def main(root,output):
 rootp=Path(root);rows=[]
 for idx,(b,s) in enumerate(SEEDS.items()):
  if not (rootp/'matched_probe_geometry'/b/'local_geometry.npz').exists():
   continue
  a=np.load(rootp/'artifacts'/f'{b}_allocation_target.npz'); l=np.load(rootp/'matched_probe_geometry'/b/'local_geometry.npz'); B=l['B']; U=a['basis']; weights=a['weights'].astype(np.float32); v=a['valid_centers'].astype(bool); B=B[v]; weights=weights[v]; modes=np.einsum('ir,nab,br->nr',U,B,U); total=np.trace(B,axis1=1,axis2=2); comp=np.maximum(total-modes.sum(1),0); sketch=np.concatenate([modes,comp[:,None],total[:,None]],1); tr,va=make_train_validation_indices(len(B),seed=17000+s+idx); scale=sketch[tr].mean(0,keepdims=True)+1e-12; x=(np.maximum(sketch,0)/scale).astype(np.float32)
  fraction=np.c_[modes,comp]/(total[:,None]+1e-12); total_feature=np.log1p(total/(np.mean(total[tr])+1e-12)); x=np.c_[fraction,total_feature].astype(np.float32)
  for seed in (0,1,2):
   fit=fit_best_fraction_router(x,weights,seed=seed,split_indices=(tr,va));m=evaluate_allocation_router(fit.router,x[va],weights[va]);rows.append({'benchmark':b,'seed':seed,'method':'learned_modal_probe_router','probe_count':U.shape[1]+1,'allocation_mse':m['mse'],'capacity_mse':m['capacity_mse'],'mode_fraction_mse':m['mode_fraction_mse'],'mode_fraction_normalized_mse':m['mode_fraction_normalized_mse'],'mode_fraction_r2':m['mode_fraction_r2'],'mode_fraction_mean_correlation':m['mode_fraction_mean_correlation'],'status':fit.status})
 out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for b in SEEDS:
  q=[r for r in rows if r['benchmark']==b];print(b,*(f'{np.mean([float(r[k]) for r in q]):.8g}' for k in ('allocation_mse','mode_fraction_mse','mode_fraction_r2','mode_fraction_mean_correlation')),sep=',')
 return 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_probe_v1');p.add_argument('--output',default='results/ga_nrl_probe_v1/modal_probe_router.csv');a=p.parse_args();raise SystemExit(main(a.root,a.output))
