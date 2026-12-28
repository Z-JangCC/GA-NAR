"""Evaluate GA-NRL with train-standardized center-state features added."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import numpy as np
from implicit_surrogate.ga_nrl import evaluate_allocation_router, fit_best_fraction_router, make_train_validation_indices
SEEDS={'synthetic':2025,'ieee118_rich':4321,'coupled_duffing':6101,'allen_cahn_2d':6102,'shallow_water_2d':6103}
def main(root,output):
 rows=[]
 for idx,b in enumerate(SEEDS):
  a=np.load(Path(root)/'artifacts'/f'{b}_allocation_target.npz');v=a['valid_centers'].astype(bool);x=np.concatenate([a['standardized_inputs'][v],a['standardized_states'][v]],1).astype(np.float32);y=a['weights'][v].astype(np.float32);d=a['basis'].shape[0];basis=np.vstack([a['basis'],np.zeros((x.shape[1]-d,a['basis'].shape[1]))]);tr,va=make_train_validation_indices(len(x),seed=17000+SEEDS[b]+idx)
  for seed in (0,1,2):
   fit=fit_best_fraction_router(x,y,seed=seed,split_indices=(tr,va),sensitivity_basis=basis,mode_eigenvalues=np.ones(basis.shape[1],dtype=np.float32));m=evaluate_allocation_router(fit.router,x[va],y[va]);rows.append({'benchmark':b,'seed':seed,'method':'state_augmented_geometry_router','allocation_mse':m['mse'],'capacity_mse':m['capacity_mse'],'mode_fraction_mse':m['mode_fraction_mse'],'mode_fraction_normalized_mse':m['mode_fraction_normalized_mse'],'mode_fraction_r2':m['mode_fraction_r2'],'mode_fraction_mean_correlation':m['mode_fraction_mean_correlation'],'validation_loss':fit.validation_loss})
 with open(output,'w',newline='') as h:w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for b in SEEDS:
  q=[r for r in rows if r['benchmark']==b];print(b,*(f'{np.mean([float(r[k]) for r in q]):.8g}' for k in ('allocation_mse','capacity_mse','mode_fraction_mse','mode_fraction_r2','mode_fraction_mean_correlation')),sep=',')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='results/ga_nrl_five/state_augmented_router.csv');a=p.parse_args();main(a.root,a.output)
