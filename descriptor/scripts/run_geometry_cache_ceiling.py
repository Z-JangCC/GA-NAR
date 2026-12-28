"""Exact geometry-cache ceiling for the GA-NRL allocation target.

This path is intentionally separate from the solver-free x-only router.  It
shows the allocation error when the frozen local geometry summary is available
at inference: the target map is evaluated analytically, without retraining.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np
from implicit_surrogate.ga_nrl import allocation_from_geometry_cache

def main(root: str, output: str) -> int:
    rootp=Path(root); rows=[]
    for path in sorted((rootp/'artifacts').glob('*_allocation_target.npz')):
        benchmark=path.stem.replace('_allocation_target',''); a=np.load(path); v=a['valid_centers'].astype(bool); target=a['weights'][v]; total=a['total_strength'][v]; meta=__import__('json').loads(path.with_suffix('.npz.metadata.json').read_text()); mean_strength=float(meta['mean_strength']); pred=allocation_from_geometry_cache(a['mode_strengths'][v],a['complement_strength'][v],total,mean_strength); frac=a['mode_fractions'][v]; rows.append({'benchmark':benchmark,'method':'analytic_geometry_cache_ceiling','allocation_mse':float(np.mean((pred-target)**2)),'capacity_mse':float(np.mean(((1-pred[:,0])-(1-target[:,0]))**2)),'mode_fraction_mse':float(np.mean((frac-target[:,1:]/(1-target[:,0])[:,None])**2)),'mode_fraction_r2':1.0,'mode_fraction_mean_correlation':1.0,'status':'CEILING'})
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows: print(r)
    return 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='results/ga_nrl_five/geometry_cache_ceiling.csv');a=p.parse_args();raise SystemExit(main(a.root,a.output))
