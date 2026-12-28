"""Nested center/direction budget sweeps for NRGD response geometry."""
from __future__ import annotations

import argparse, csv, json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'scripts'))
from implicit_surrogate.ga_nrl import build_local_mode_geometry, build_mode_capacity_targets
from implicit_surrogate.sensitivity.directional_jacobian_variation import estimate_directional_variation
from implicit_surrogate.sensitivity.directions import generate_geometry_directions
from implicit_surrogate.sensitivity.dominant_subspace import identify_dominant_subspace
from implicit_surrogate.sensitivity.sensitivity_matrix import build_sensitivity_matrices
from run_five_benchmark_experiments import BENCHMARK_BUDGETS, SPECS, _dataset

CENTER_SWEEPS={"synthetic":(96,192,384,768),"ieee118_rich":(24,48,96,192),"coupled_duffing":(128,256,512,1024),"allen_cahn_2d":(192,384,768,1536),"shallow_water_2d":(160,320,640,1280)}
DIRECTION_SWEEPS={"synthetic":(2,4,6,8,12),"ieee118_rich":(2,4,6,8,12),"coupled_duffing":(2,4,6,10,16),"allen_cahn_2d":(2,4,6,8,12),"shallow_water_2d":(2,4,6,10,16)}

def _write(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)

def run_one(name, root):
    budget=BENCHMARK_BUDGETS[name]; max_centers=max(CENTER_SWEEPS[name]); max_dirs=max(DIRECTION_SWEEPS[name]); system=SPECS[name][0]()
    stats, centers_std, center_parameters, center_states=_dataset(system,SPECS[name][1],centers=max_centers)
    directions=generate_geometry_directions(max_centers,system.parameter_dimension,directions_per_center=max_dirs,num_rademacher_probes=0,seed=7000+SPECS[name][1])
    solve_target=(lambda p,i,c: system.continue_between(c,i,p)) if name=='ieee118_rich' else (lambda p,i,c: system.solve_state(p,initial_state=i))
    variation=estimate_directional_variation(system,centers_std,center_states,center_parameters,stats.q_std,stats.z_std,stats.retained_q_indices,directions.unit_directions,directions.rademacher_probes,scales=(0.02,),solve_target=solve_target,estimator='full_jacobian_matrix',parallel_workers=4 if name=='ieee118_rich' else 1)
    rows=[]
    max_energy=variation.energies[0.02].reshape(max_centers,max_dirs); max_mask=variation.valid_pair_mask.reshape(max_centers,max_dirs); max_geometry=build_local_mode_geometry(max_energy,directions.unit_directions,max_mask,scale=0.02); max_spectrum=build_sensitivity_matrices(max_energy.reshape(-1),directions.unit_directions.reshape(-1,system.parameter_dimension),max_mask.reshape(-1))[1]; reference_subspace=identify_dominant_subspace(max_spectrum,rank_cap=budget['rank_cap'],rank_floor=budget['rank_floor']); reference_basis=reference_subspace.basis; reference_target=build_mode_capacity_targets(max_geometry,reference_basis)
    for center_count in CENTER_SWEEPS[name]:
        for direction_count in DIRECTION_SWEEPS[name]:
            energy=variation.energies[0.02].reshape(max_centers,max_dirs)[:center_count,:direction_count]; mask=variation.valid_pair_mask.reshape(max_centers,max_dirs)[:center_count,:direction_count]; dirs=directions.unit_directions[:center_count,:direction_count]
            _,normalized,_=build_sensitivity_matrices(energy.reshape(-1),dirs.reshape(-1,system.parameter_dimension),mask.reshape(-1))
            subspace=identify_dominant_subspace(normalized,rank_cap=budget['rank_cap'],rank_floor=budget['rank_floor'])
            geometry=build_local_mode_geometry(energy,dirs,mask,scale=0.02); target=build_mode_capacity_targets(geometry,subspace.basis); valid=target.valid_centers
            common=min(subspace.rank_used,reference_basis.shape[1]); overlap=float(np.linalg.norm(subspace.basis[:,:common].T@reference_basis[:,:common],ord='fro')**2/common)
            width=min(target.weights.shape[1],reference_target.weights.shape[1]); ref_valid=reference_target.valid_centers[:center_count]; common_valid=valid & ref_valid; drift=float(np.mean((target.weights[common_valid,:width]-reference_target.weights[:center_count,:width][common_valid])**2)) if np.any(common_valid) else np.nan
            rows.append({'benchmark':name,'center_count':center_count,'directions_per_center':direction_count,'num_pairs':center_count*direction_count,'invalid_pair_rate':float(variation.invalid_rate),'rank':subspace.rank_used,'r90':subspace.r90,'captured_mass':subspace.captured_mass,'basis_overlap_to_max':overlap,'allocation_drift_to_max':drift,'mean_capacity':float(np.mean(target.total_capacity[valid])),'status':'RESOLVED'})
    _write(root/'budget_sweeps'/f'{name}.csv',rows); return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output-root',default='results/ga_nrl_five'); p.add_argument('--benchmark',choices=('all',*SPECS),default='all'); a=p.parse_args(); names=list(SPECS) if a.benchmark=='all' else [a.benchmark]; all_rows=[]
    for name in names: all_rows.extend(run_one(name,Path(a.output_root)))
    _write(Path(a.output_root)/'budget_sweep_summary.csv',all_rows); print(json.dumps({'rows':len(all_rows),'benchmarks':names},indent=2)); return 0
if __name__=='__main__': raise SystemExit(main())
