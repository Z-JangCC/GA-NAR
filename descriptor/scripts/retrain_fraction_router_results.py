"""Retrain GA-NRL routers from frozen artifacts with fraction-aware selection."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from implicit_surrogate.ga_nrl import evaluate_allocation_router, fit_best_fraction_router, make_train_validation_indices

SEEDS={"synthetic":2025,"ieee118_rich":4321,"coupled_duffing":6101,"allen_cahn_2d":6102,"shallow_water_2d":6103}

def main(root: str, output_root: str) -> int:
    root_path=Path(root); out=Path(output_root); out.mkdir(parents=True,exist_ok=True)
    source_rows=list(csv.DictReader((root_path/'baseline_comparison.csv').open(newline='')))
    updated=[r for r in source_rows if r['method']!='ga_nrl_geometry_router']
    allocation_rows=[]
    for idx,b in enumerate(SEEDS):
        a=np.load(root_path/'artifacts'/f'{b}_allocation_target.npz'); valid=a['valid_centers'].astype(bool); x=a['standardized_inputs'][valid].astype(np.float32); y=a['weights'][valid].astype(np.float32); tr,va=make_train_validation_indices(len(x),seed=17000+SEEDS[b]+idx)
        for seed in (0,1,2):
            fit=fit_best_fraction_router(x,y,seed=seed,split_indices=(tr,va),sensitivity_basis=a['basis'],mode_eigenvalues=np.ones(a['basis'].shape[1],dtype=np.float32))
            m=evaluate_allocation_router(fit.router,x[va],y[va]); base=dict(next(r for r in source_rows if r['benchmark']==b and r['method']=='ga_nrl_geometry_router' and int(r['seed'])==seed));
            for key,val in {'allocation_mse':m['mse'],'capacity_mse':m['capacity_mse'],'mode_fraction_mse':m['mode_fraction_mse'],'mode_fraction_normalized_mse':m['mode_fraction_normalized_mse'],'mode_fraction_r2':m['mode_fraction_r2'],'mode_fraction_mean_correlation':m['mode_fraction_mean_correlation'],'mode_fraction_correlations':json.dumps(m['mode_fraction_correlations']),'train_loss':fit.train_loss,'validation_loss':fit.validation_loss,'router_selection':'fraction_weight_10_validation_selected'}.items(): base[key]=str(val)
            updated.append(base); allocation_rows.append(base)
    def write(path,rows):
        with path.open('w',newline='') as h:
            fields=sorted({k for r in rows for k in r});w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
    write(out/'baseline_comparison.csv',updated); write(out/'allocation_router.csv',allocation_rows)
    print('wrote',out/'baseline_comparison.csv','rows',len(updated)); return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output-root',default='results/ga_nrl_five_fraction_fixed');a=p.parse_args();raise SystemExit(main(a.root,a.output_root))
