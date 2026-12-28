"""Run only the replacement physical Duffing main matrix on seven GPUs."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
worker = r'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
import sys
r = ExperimentRunner('.', get_profile('full'), device='cuda:0')
model = sys.argv[1]
for job in enumerate_jobs(r.profile):
    if job.family == 'main' and job.system == 'duffing' and job.model == model:
        r.run_job(job, force=True)
'''
models = ("relu", "gelu", "silu", "swiglu", "resmlp", "fourier", "ganr")
processes = []
for index, model in enumerate(models):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = str(index)
    processes.append(subprocess.Popen([sys.executable, "-c", worker, model], cwd=ROOT, env=env))
codes = [process.wait() for process in processes]
if any(code != 0 for code in codes):
    raise SystemExit(f"workers failed: {codes}")
