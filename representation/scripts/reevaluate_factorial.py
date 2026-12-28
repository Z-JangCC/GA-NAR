"""Re-evaluate existing factorial checkpoints with expanded diagnostics."""
from __future__ import annotations
import json, os, subprocess, sys
import argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
worker=r'''
from types import SimpleNamespace
from dataclasses import replace
import json, sys, torch, numpy as np
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
from nonlinear_geometry.models import build_model, ModularResMLP, PhysicsSkipModel
from nonlinear_geometry.training import Standardizer
r=ExperimentRunner('.',get_profile('full'),device='cuda:0')
job_id=sys.argv[1]
job=next(j for j in enumerate_jobs(r.profile) if j.job_id==job_id)
checkpoint=torch.load(r.checkpoint_dir/f'{job_id}.pt',map_location='cpu',weights_only=False)
system,bundle,arrays=r._training_inputs(job)
spec=r._model_spec(job,system.input_dim,system.output_dim)
legacy_keys = any(k.startswith('input.') for k in checkpoint['state_dict'])
if job.model == 'ganr' and legacy_keys:
    # Legacy GA-NR checkpoints predate the generic PhysicsSkipModel wrapper.
    legacy_base=checkpoint['state_dict'].get('physics_base_raw')
    legacy_sens=checkpoint['state_dict'].get('physics_sensitivity_raw')
    has_legacy_physics = (legacy_base is not None and legacy_sens is not None
                          and legacy_base.numel() > 0 and legacy_sens.numel() > 0)
    model=ModularResMLP(system.input_dim, system.output_dim, width=spec.width,
        depth=spec.depth, nonlinearity='ganr', router_enabled=spec.router_enabled,
        multiplicative_gate=spec.multiplicative_gate,
        ganr_kwargs=dict(spec.ganr_kwargs), physics_base=legacy_base if has_legacy_physics else None,
        physics_sensitivity=legacy_sens if has_legacy_physics else None)
elif spec.physics_base is not None and not any(k.startswith('base.') for k in checkpoint['state_dict']):
    # Legacy non-GA baselines stored the predictor directly; wrap it only
    # after loading the legacy-compatible inner state.
    inner=build_model(replace(spec, physics_base=None, physics_sensitivity=None), system.input_dim, system.output_dim)
    inner_state=checkpoint['state_dict']; inner_target=inner.state_dict()
    inner_state={k:v for k,v in inner_state.items() if k in inner_target and tuple(v.shape)==tuple(inner_target[k].shape)}
    inner.load_state_dict(inner_state,strict=False)
    model=PhysicsSkipModel(inner, spec.physics_base, spec.physics_sensitivity)
else:
    model=build_model(spec,system.input_dim,system.output_dim)
state=checkpoint['state_dict']
target=model.state_dict()
state={k:v for k,v in state.items() if k in target and tuple(v.shape)==tuple(target[k].shape)}
model.load_state_dict(state,strict=False)
fit=SimpleNamespace(model=model,target_standardizer=Standardizer.from_dict(checkpoint['target_standardizer']),best_val_loss=checkpoint['best_val_loss'],best_step=checkpoint['best_step'],elapsed_seconds=checkpoint['elapsed_seconds'])
row,quintiles,diagnostics=r._evaluate(job,system,bundle,fit,spec,sum(p.numel() for p in model.parameters() if p.requires_grad))
path=r.job_dir/f'{job_id}.json'; payload=json.loads(path.read_text()) if path.exists() else {}
payload['run']=row; payload['quintiles']=quintiles; path.write_text(json.dumps(payload,indent=2,sort_keys=True))
np.savez_compressed(r.diagnostic_dir/f'{job_id}.npz',**diagnostics)
'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import enumerate_jobs
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--systems", nargs="*", default=None,
    help="optionally restrict re-evaluation to named systems",
)
args = parser.parse_args()
selected_systems = set(args.systems or ())
ids=[
    j.job_id for j in enumerate_jobs(get_profile('full'))
    if j.family == 'all_physics_factorial'
    and (not selected_systems or j.system in selected_systems)
]
for start in range(0,len(ids),8):
    ps=[]
    for i,job_id in enumerate(ids[start:start+8]):
        env=os.environ.copy(); env['PYTHONPATH']=str(ROOT/'src'); env['CUDA_VISIBLE_DEVICES']=str(i)
        ps.append(subprocess.Popen([sys.executable,'-c',worker,job_id],cwd=ROOT,env=env))
    codes=[p.wait() for p in ps]
    if any(c for c in codes): raise SystemExit(codes)
