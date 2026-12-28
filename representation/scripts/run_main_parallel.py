"""Run the versioned main matrix across available CUDA devices."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
groups = [
    (system, model)
    for system in ("controlled", "ac_power", "duffing")
    for model in ("relu", "gelu", "silu", "swiglu", "resmlp", "fourier", "ganr")
]
worker = r'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
import sys
r = ExperimentRunner('.', get_profile('full'), device='cuda:0')
system, model = sys.argv[1:]
for job in enumerate_jobs(r.profile):
    if job.family == 'main' and job.system == system and job.model == model:
        r.run_job(job, force=True)
'''

processes = []
for index, (system, model) in enumerate(groups):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = str(index % 8)
    processes.append(
        subprocess.Popen(
            [sys.executable, "-c", worker, system, model],
            cwd=ROOT,
            env=env,
        )
    )
codes = [process.wait() for process in processes]
if any(code != 0 for code in codes):
    raise SystemExit(f"workers failed: {codes}")
