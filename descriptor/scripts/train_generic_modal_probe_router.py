"""Train the non-leaking learned modal-probe router.

Inputs are train-standardized raw probe energies and total energy.  No target
fractions are used as features and no physics-base fraction shortcut is used;
the MLP learns the probe-to-allocation map with fraction-weighted loss.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from implicit_surrogate.ga_nrl import build_mode_capacity_targets, evaluate_allocation_router, fit_best_fraction_router, make_train_validation_indices
SEEDS={'synthetic':2025,'ieee118_rich':4321,'coupled_duffing':6101,'allen_cahn_2d':6102,'shallow_water_2d':6103}
def main(root: str, output: str) -> int:
 rootp=Path(root); rows=[]
 for idx,(b,s) in enumerate(SEEDS.items()):
  g=np.load(rootp/'matched_probe_geometry'/b/'local_geometry.npz'); B=g['B']; a=np.load(rootp/'artifacts'/f'{b}_allocation_target.npz'); v=a['valid_centers'].astype(bool); B=B[v]; rank=a['basis'].shape[1]; meta=json.loads((rootp/'artifacts'/f'{b}_allocation_target.npz.metadata.json').read_text()); mean_strength=float(meta['mean_strength']); eig,U=np.linalg.eigh((B.mean(0)+B.mean(0).T)/2); U=U[:,::-1][:,:rank]; target=build_mode_capacity_targets(B,U,mean_strength=mean_strength); total=target.total_strength; sketch=np.concatenate([target.mode_strengths,target.complement_strength[:,None],total[:,None]],1); train_idx,valid_idx=make_train_validation_indices(len(B),seed=17000+s+idx); mu=sketch[train_idx].mean(0,keepdims=True); sd=sketch[train_idx].std(0,keepdims=True).clip(min=1e-12); x=((sketch-mu)/sd).astype(np.float32); y=target.weights.astype(np.float32)
  for seed in (0,1,2):
   fit=fit_best_fraction_router(x,y,seed=seed,split_indices=(train_idx,valid_idx)); m= evaluate_allocation_router(fit.router,x[valid_idx],y[valid_idx]); rows.append({'benchmark':b,'seed':seed,'method':'learned_modal_probe_router','allocation_mse':m['mse'],'capacity_mse':m['capacity_mse'],'mode_fraction_mse':m['mode_fraction_mse'],'mode_fraction_normalized_mse':m['mode_fraction_normalized_mse'],'mode_fraction_mean_correlation':m['mode_fraction_mean_correlation'],'status':fit.status})
 out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',newline='') as h: w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for b in SEEDS:
   q=[r for r in rows if r['benchmark']==b]; print(b,*(f'{np.mean([float(r[k]) for r in q]):.8g}' for k in ('allocation_mse','mode_fraction_mse','mode_fraction_normalized_mse','mode_fraction_mean_correlation')),sep=',')
 return 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='results/ga_nrl_five/generic_modal_probe_router.csv');a=p.parse_args();raise SystemExit(main(a.root,a.output))
