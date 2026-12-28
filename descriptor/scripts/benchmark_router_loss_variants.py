"""Fast ablation of fraction emphasis/depth on frozen formal artifacts."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from implicit_surrogate.ga_nrl import evaluate_allocation_router, fit_allocation_router, make_train_validation_indices
SEEDS={'synthetic':2025,'ieee118_rich':4321,'coupled_duffing':6101,'allen_cahn_2d':6102,'shallow_water_2d':6103}
def main(root, output):
 rows=[]
 variants=[('base',1.0,2,128),('fraction_x3',3.0,2,128),('fraction_x10',10.0,2,128),('deep_x3',3.0,4,256),('deep_x10',10.0,4,256)]
 for idx,b in enumerate(SEEDS):
  a=np.load(Path(root)/'artifacts'/f'{b}_allocation_target.npz'); valid=a['valid_centers'].astype(bool); x=a['standardized_inputs'][valid].astype(np.float32); y=a['weights'][valid].astype(np.float32); tr,va=make_train_validation_indices(len(x),seed=17000+SEEDS[b]+idx)
  for name,fw,depth,width in variants:
   vals=[]
   for seed in (0,1,2):
    fit=fit_allocation_router(x,y,hidden_width=width,depth=depth,max_epochs=300,patience=30,seed=seed,sensitivity_basis=a['basis'],mode_eigenvalues=np.ones(a['basis'].shape[1]),split_indices=(tr,va),fraction_weight=fw)
    m=evaluate_allocation_router(fit.router,x[va],y[va]); vals.append(m)
   rows.append({'benchmark':b,'variant':name,'allocation_mse':np.mean([m['mse'] for m in vals]),'capacity_mse':np.mean([m['capacity_mse'] for m in vals]),'mode_fraction_mse':np.mean([m['mode_fraction_mse'] for m in vals]),'mode_fraction_r2':np.mean([m['mode_fraction_r2'] for m in vals]),'mode_fraction_mean_correlation':np.mean([m['mode_fraction_mean_correlation'] for m in vals])})
 with open(output,'w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for r in rows: print(r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='results/ga_nrl_five/router_loss_variants.csv');a=p.parse_args();main(a.root,a.output)
