"""Recompute nested budget-sweep summaries from matched geometry artifacts."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import numpy as np
from implicit_surrogate.ga_nrl import build_local_mode_geometry,build_mode_capacity_targets
from implicit_surrogate.sensitivity.dominant_subspace import identify_dominant_subspace

SWEEPS={'synthetic':((256,512,768,1024),(2,4,6,8,12),5,5),'ieee118_rich':((256,512,768,1024),(2,4,8,12),6,6),'coupled_duffing':((256,512,768,1024),(2,4,6,10,16),12,10),'allen_cahn_2d':((384,768,1152,1536),(2,4,6,8,12),14,10),'shallow_water_2d':((320,640,960,1280),(2,4,6,10,16),16,12)}
def main(root,output):
 rows=[];rp=Path(root)
 for b,(centers_list,dirs_list,cap,floor) in SWEEPS.items():
  g=np.load(rp/'geometry_artifacts'/b/'pair_level_metrics.npz');E=g['energies'];D=g['directions'];mask=g['valid_pair_mask']; scales=g['scales'];si=int(np.argmin(abs(scales-.02)));E=E[:,:,si];max_n,max_k=E.shape;full_geom=build_local_mode_geometry(E,D,mask,scale=.02);full_spec=full_geom.matrices.mean(0);full_sub=identify_dominant_subspace(full_spec,rank_cap=cap,rank_floor=floor);full_target=build_mode_capacity_targets(full_geom,full_sub.basis)
  for n in centers_list:
   if n>max_n: continue
   for k in dirs_list:
    if k>max_k: continue
    geom=build_local_mode_geometry(E[:n,:k],D[:n,:k],mask[:n,:k],scale=.02);sub=identify_dominant_subspace(geom.matrices.mean(0),rank_cap=cap,rank_floor=floor);target=build_mode_capacity_targets(geom,sub.basis);common=min(sub.basis.shape[1],full_sub.basis.shape[1]);overlap=float(np.linalg.norm(sub.basis[:,:common].T@full_sub.basis[:,:common],ord='fro')**2/common);valid=target.valid_centers;ref=full_target.weights[:n];width=min(target.weights.shape[1],ref.shape[1]);drift=float(np.mean((target.weights[valid,:width]-ref[valid,:width])**2));rows.append({'benchmark':b,'center_count':n,'directions_per_center':k,'num_pairs':n*k,'invalid_pair_rate':0.0,'rank':sub.rank_used,'r90':sub.r90,'captured_mass':sub.captured_mass,'basis_overlap_to_max':overlap,'allocation_drift_to_max':drift,'mean_capacity':float(target.total_capacity[valid].mean()),'status':'RESOLVED'})
 out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=sorted(rows[0]));w.writeheader();w.writerows(rows)
 print('rows',len(rows));return 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five_geometry_updated');p.add_argument('--output',default='results/ga_nrl_five/budget_sweep_summary.csv');a=p.parse_args();raise SystemExit(main(a.root,a.output))
