"""Generate matched h=0.02 local geometry for the learned modal-probe path."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from run_five_benchmark_experiments import BENCHMARK_BUDGETS,SPECS,_dataset
from implicit_surrogate.ga_nrl import build_local_mode_geometry
from implicit_surrogate.sensitivity.directions import generate_geometry_directions
from implicit_surrogate.sensitivity.directional_jacobian_variation import estimate_directional_variation
def main(output_root,benchmark):
    names=list(SPECS) if benchmark=='all' else [benchmark];out=Path(output_root)
    for index,name in enumerate(names):
        budget=BENCHMARK_BUDGETS[name]; system=SPECS[name][0](); run_seed=SPECS[name][1]+index; stats,centers_std,params,states=_dataset(system,run_seed,centers=budget['centers']);dirs=generate_geometry_directions(budget['centers'],system.parameter_dimension,directions_per_center=budget['directions'],num_rademacher_probes=0,seed=7000+run_seed); solve=(lambda p,z,q:system.continue_between(q,z,p)) if name=='ieee118_rich' else (lambda p,z,q:system.solve_state(p,initial_state=z)); var=estimate_directional_variation(system,centers_std,states,params,stats.q_std,stats.z_std,stats.retained_q_indices,dirs.unit_directions,dirs.rademacher_probes,scales=(0.02,),solve_target=solve,estimator='full_jacobian_matrix',parallel_workers=4 if name=='ieee118_rich' else 1);E=var.energies[0.02].reshape(budget['centers'],budget['directions']);M=var.valid_pair_mask.reshape(budget['centers'],budget['directions']);geom=build_local_mode_geometry(E,dirs.unit_directions,M,scale=0.02);root=out/'matched_probe_geometry'/name;root.mkdir(parents=True,exist_ok=True);np.savez_compressed(root/'local_geometry.npz',B=geom.matrices,directions=dirs.unit_directions,energies=E,valid_centers=geom.valid_centers);print(name,geom.matrices.shape)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-root',default='results/ga_nrl_five');p.add_argument('--benchmark',default='all');a=p.parse_args();main(a.output_root,a.benchmark)
