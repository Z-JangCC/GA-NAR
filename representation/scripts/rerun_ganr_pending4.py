import os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
worker=r'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
import sys
r=ExperimentRunner('.',get_profile('full'),device='cuda:0')
s,seed=sys.argv[1],int(sys.argv[2])
for j in enumerate_jobs(r.profile):
    if j.family=='all_physics_factorial' and j.system==s and j.model=='ganr' and j.variant=='no_physics' and j.seed==int(seed):
        r.run_job(j,force=True)
'''
jobs=[('duffing',47),('allen_cahn',29),('shallow_water',29),('shallow_water',47)]
ps=[]
for i,(s,seed) in enumerate(jobs):
 e=os.environ.copy(); e['PYTHONPATH']=str(ROOT/'src'); e['CUDA_VISIBLE_DEVICES']=str(i)
 ps.append(subprocess.Popen([sys.executable,'-c',worker,s,str(seed)],cwd=ROOT,env=e))
codes=[p.wait() for p in ps]
if any(c for c in codes): raise SystemExit(codes)
