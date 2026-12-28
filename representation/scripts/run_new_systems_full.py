"""Run all full-profile jobs for the three large replacement systems."""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
systems = ("ieee118", "allen_cahn", "shallow_water")
worker = r'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
import sys
r=ExperimentRunner('.', get_profile('full'), device='cuda:0')
system,family,model,variant,seed=sys.argv[1:]
seed=int(seed)
for j in enumerate_jobs(r.profile):
    if j.system==system and j.family==family and j.model==model and j.variant==variant and j.seed==seed:
        r.run_job(j, force=False)
'''
jobs=[]
for system in systems:
    for model in ("relu","gelu","silu","swiglu","resmlp","fourier","ganr"):
        for seed in (11,29,47): jobs.append((system,"main",model,"default",seed))
    for variant in ("with_router","no_router","no_geom","no_gate"):
        jobs.append((system,"ablation","ganr",variant,11))
for start in range(0, len(jobs), 8):
    processes=[]
    for index,job in enumerate(jobs[start:start+8]):
        env=os.environ.copy(); env["PYTHONPATH"]=str(ROOT/"src"); env["CUDA_VISIBLE_DEVICES"]=str(index)
        processes.append(subprocess.Popen([sys.executable,"-c",worker,*map(str,job)],cwd=ROOT,env=env))
    codes=[p.wait() for p in processes]
    if any(code!=0 for code in codes): raise SystemExit(f"workers failed: {codes}")
