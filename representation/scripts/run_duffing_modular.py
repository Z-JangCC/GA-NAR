"""Run the complete Duffing modular factorial benchmark across GPUs."""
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
r = ExperimentRunner('.', get_profile('modular'), device='cuda:0')
model, variant, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
for job in enumerate_jobs(r.profile):
    if (job.family == 'modular_main' and job.system == 'duffing'
            and job.model == model and job.variant == variant and job.seed == seed):
        r.run_job(job, force=False)
'''
processes = []
jobs = [(model, variant, seed)
        for model in ("relu", "gelu", "silu", "swiglu", "ganr")
        for variant in ("prediction", "geom")
        for seed in (11, 29, 47)]
for index, (model, variant, seed) in enumerate(jobs):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = str(index % 8)
    processes.append(subprocess.Popen([sys.executable, "-c", worker, model, variant, str(seed)], cwd=ROOT, env=env))
codes = [process.wait() for process in processes]
if any(code != 0 for code in codes):
    raise SystemExit(f"workers failed: {codes}")
