"""Create the unified Table-4 router comparison with capacity diagnostics."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from implicit_surrogate.ga_nrl import build_mode_capacity_targets, make_train_validation_indices

SEEDS={'synthetic':2025,'ieee118_rich':4321,'coupled_duffing':6101,'allen_cahn_2d':6102,'shallow_water_2d':6103}

def main(root: str, output: str) -> int:
    rootp=Path(root); rows=[]
    base=list(csv.DictReader((rootp/'baseline_comparison.csv').open(newline='')))
    methods=[('ga_nrl_geometry_router','NRGD (deployable)'),('input_only_simplex_router','Raw-input control'),('random_geometry_router','Random-projector control'),('scalar_capacity_uniform_router','Intensity-only control'),('constant_mean_target','Mean-target control')]
    for idx,(b,seed) in enumerate(SEEDS.items()):
        a=np.load(rootp/'artifacts'/f'{b}_allocation_target.npz');v=a['valid_centers'].astype(bool);target=a['weights'][v]
        tr,va=make_train_validation_indices(len(target),seed=17000+seed+idx);alpha=1-target[:,0]; alpha_var=float(np.var(alpha[va]))
        # Main table: all rows use deployable input contracts only.
        for method,label in methods:
            q=[r for r in base if r['benchmark']==b and r['method']==method]
            rows.append({'benchmark':b,'input':label,'allocation_mse':float(np.mean([float(r['allocation_mse']) for r in q])),'capacity_mse':float(np.mean([float(r['capacity_mse']) for r in q])),'capacity_r2':1-float(np.mean([float(r['capacity_mse']) for r in q]))/max(alpha_var,1e-12),'fraction_r2':float(np.mean([float(r['mode_fraction_r2']) for r in q])),'fraction_mean_correlation':float(np.mean([float(r['mode_fraction_mean_correlation']) for r in q]))})
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('wrote',out,'rows',len(rows));return 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='paper_outputs/tables/table4_router_comparison.csv');a=p.parse_args();raise SystemExit(main(a.root,a.output))
