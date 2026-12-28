"""Out-of-distribution operating-region allocation evaluation."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src')); sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from implicit_surrogate.ga_nrl import build_local_mode_geometry, build_mode_capacity_targets, evaluate_allocation_router, fit_allocation_router
from implicit_surrogate.sensitivity.directional_jacobian_variation import estimate_directional_variation
from implicit_surrogate.sensitivity.directions import generate_geometry_directions
from implicit_surrogate.sensitivity.dominant_subspace import identify_dominant_subspace
from run_five_benchmark_experiments import BENCHMARK_BUDGETS,SPECS,_dataset

def _write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=sorted({k for r in rows for k in r}));w.writeheader();w.writerows(rows)

def run_one(name,root,seed_offset=0):
    budget=BENCHMARK_BUDGETS[name]; system=SPECS[name][0](); centers=min(64,budget['centers']); stats,x_id,q_id,z_id=_dataset(system,SPECS[name][1],centers=budget['centers'],seed_offset=seed_offset)
    target_archive=np.load(Path(root)/'artifacts'/f'{name}_allocation_target.npz'); basis=target_archive['basis']; target_id=target_archive['weights'][:centers]; valid=target_archive['valid_centers'][:centers].astype(bool); x_train=x_id[:centers][valid]; y_train=target_id[valid]
    router=fit_allocation_router(x_train,y_train,hidden_width=128,max_epochs=300,patience=30,seed=0,sensitivity_basis=basis,mode_eigenvalues=np.ones(basis.shape[1]))
    router=router.router
    factor=1.5 if name!='ieee118_rich' else 1.25; q_ood=system.base_parameter[None,:]+factor*(q_id[:centers]-system.base_parameter[None,:]); z_ood=system.solve_states(q_ood); x_ood=stats.q_mean*0 # placeholder
    x_ood=stats.q_std*0 + ((q_ood-stats.q_mean)/stats.q_std)[...,stats.retained_q_indices]
    directions=generate_geometry_directions(centers,system.parameter_dimension,directions_per_center=4,num_rademacher_probes=0,seed=17000+SPECS[name][1]); solve_target=(lambda p,i,c: system.continue_between(c,i,p)) if name=='ieee118_rich' else (lambda p,i,c: system.solve_state(p,initial_state=i))
    variation=estimate_directional_variation(system,x_ood,z_ood,q_ood,stats.q_std,stats.z_std,stats.retained_q_indices,directions.unit_directions,directions.rademacher_probes,scales=(0.02,),solve_target=solve_target,estimator='full_jacobian_matrix',parallel_workers=4 if name=='ieee118_rich' else 1)
    estimate=variation.sensitivity_estimates[0.02]; spectrum=0.5*(estimate.normalized_matrix+estimate.normalized_matrix.T); subspace=identify_dominant_subspace(spectrum,rank_cap=budget['rank_cap'],rank_floor=budget['rank_floor']); geometry=build_local_mode_geometry(variation.energies[0.02].reshape(centers,4),directions.unit_directions,variation.valid_pair_mask.reshape(centers,4),scale=.02); target=build_mode_capacity_targets(geometry,basis); valid_ood=target.valid_centers; metrics=evaluate_allocation_router(router,x_ood[valid_ood],target.weights[valid_ood]); train_metrics=evaluate_allocation_router(router,x_train,y_train); common_basis=min(basis.shape[1],subspace.basis.shape[1]); overlap=float(np.linalg.norm(basis[:,:common_basis].T@subspace.basis[:,:common_basis],ord='fro')**2/common_basis)
    row={'benchmark':name,'status':'RESOLVED','id_centers':int(valid.sum()),'ood_centers':int(valid_ood.sum()),'ood_factor':factor,'id_allocation_mse':train_metrics['mse'],'ood_allocation_mse':metrics['mse'],'ood_capacity_mse':metrics['capacity_mse'],'ood_mode_fraction_mse':metrics['mode_fraction_mse'],'ood_vs_id_mse_ratio':metrics['mse']/(train_metrics['mse']+1e-12),'id_mean_capacity':train_metrics['mean_target_capacity'],'ood_mean_capacity':metrics['mean_target_capacity'],'capacity_shift':metrics['mean_target_capacity']-train_metrics['mean_target_capacity'],'basis_overlap_id_ood':overlap,'ood_rank':subspace.rank_used,'ood_r90':subspace.r90,'invalid_pair_rate':variation.invalid_rate}
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--benchmark',choices=('all',*SPECS),default='all');a=p.parse_args(); names=list(SPECS) if a.benchmark=='all' else [a.benchmark]; rows=[]
    for i,name in enumerate(names): rows.append(run_one(name,Path(a.root),i))
    _write(Path(a.root)/'ood_summary.csv',rows); Path(a.root,'ood_summary.json').write_text(json.dumps(rows,indent=2)); print(json.dumps(rows,indent=2)); return 0
if __name__=='__main__':raise SystemExit(main())
