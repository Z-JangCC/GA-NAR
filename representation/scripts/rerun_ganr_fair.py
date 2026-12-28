from __future__ import annotations
import os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
worker=r'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
import sys
r=ExperimentRunner('.',get_profile('full'),device='cuda:0')
s,v,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
for j in enumerate_jobs(r.profile):
    if j.family=='all_physics_factorial' and j.system==s and j.model=='ganr' and j.variant==v and j.seed==seed:
        r.run_job(j,force=True)
'''
jobs=[(s,v,seed) for s in ('controlled','ac_power','duffing','ieee118','allen_cahn','shallow_water')
      for v in ('no_physics','physics') for seed in (11,29,47)]
for start in range(0,len(jobs),8):
    ps=[]
    for i,(s,v,seed) in enumerate(jobs[start:start+8]):
        e=os.environ.copy(); e['PYTHONPATH']=str(ROOT/'src'); e['CUDA_VISIBLE_DEVICES']=str(i)
        ps.append(subprocess.Popen([sys.executable,'-c',worker,s,v,str(seed)],cwd=ROOT,env=e))
    codes=[p.wait() for p in ps]
    if any(c for c in codes): raise SystemExit(codes)
