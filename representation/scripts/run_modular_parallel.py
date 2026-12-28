"""Run the complete modular plug-in factorial across the available GPUs."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = r'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
import sys
r = ExperimentRunner('.', get_profile('modular'), device='cuda:0')
system, model, variant, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
for job in enumerate_jobs(r.profile):
    if (job.family == 'modular_main' and job.system == system
            and job.model == model and job.variant == variant
            and job.seed == seed):
        r.run_job(job, force=False)
        break
'''

systems = ('controlled', 'ac_power', 'duffing', 'ieee118', 'allen_cahn', 'shallow_water')
jobs = [
    (system, model, variant, seed)
    for system in systems
    for model in ('relu', 'gelu', 'silu', 'swiglu', 'ganr')
    for variant in ('prediction', 'geom')
    for seed in (11, 29, 47)
]

for start in range(0, len(jobs), 8):
    processes = []
    for index, job in enumerate(jobs[start:start + 8]):
        env = os.environ.copy()
        env['PYTHONPATH'] = str(ROOT / 'src')
        env['CUDA_VISIBLE_DEVICES'] = str(index)
        processes.append(
            subprocess.Popen(
                [sys.executable, '-c', WORKER, *map(str, job)],
                cwd=ROOT,
                env=env,
            )
        )
    codes = [process.wait() for process in processes]
    if any(code != 0 for code in codes):
        raise SystemExit(f'workers failed: {codes}')
