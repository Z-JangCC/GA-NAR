from __future__ import annotations
import os, subprocess, sys, glob
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
worker=r'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
import sys
r=ExperimentRunner('.',get_profile('full'),device='cuda:0'); target=sys.argv[1]
for j in enumerate_jobs(r.profile):
    if j.job_id==target: r.run_job(j,force=False); break
'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import enumerate_jobs
expected={j.job_id for j in enumerate_jobs(get_profile('full'))}
actual={Path(x).stem for x in glob.glob('results/full/jobs/*.json')}
missing=sorted(expected-actual)
for start in range(0,len(missing),8):
    ps=[]
    for i,jid in enumerate(missing[start:start+8]):
        e=os.environ.copy(); e['PYTHONPATH']=str(ROOT/'src'); e['CUDA_VISIBLE_DEVICES']=str(i)
        ps.append(subprocess.Popen([sys.executable,'-c',worker,jid],cwd=ROOT,env=e))
    codes=[p.wait() for p in ps]
    if any(c for c in codes): raise SystemExit(codes)
