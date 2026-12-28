"""Replay residual-control validation checkpoints."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,torch
from rebuttal.run_e06_ieee_residual_control_v9 import CONFIG,INDICES,MANIFEST,PARENT,ROOT,STATUS,network
from rebuttal.run_e06_joint_operator import sha,state_sha,system_arrays
TRAINING=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_RESIDUAL_CONTROL_V9"; HOLDOUT=ROOT/"configs/gypj_e06_ieee_residual_holdout_locked_v9.json"; QUALITY=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_RESIDUAL_HOLDOUT_V9/label_quality.json"
def verify(output:Path):
 m=json.loads(MANIFEST.read_text()); h=json.loads(HOLDOUT.read_text()); q=json.loads(QUALITY.read_text())
 if m['status']!=STATUS or m['source_hashes']['config']!=sha(CONFIG) or m['parent_v5_manifest_sha256']!=sha(PARENT) or m['v9_runner_sha256']!=sha(ROOT/'rebuttal/run_e06_ieee_residual_control_v9.py') or h['status']!='LOCKED_IEEE_RESIDUAL_CONTROL_HOLDOUT_UNEVALUATED' or q['manifest_sha256']!=sha(HOLDOUT) or q['labels_sha256']!=sha(QUALITY.with_name('labels.npz')) or any(q['exact_input_overlaps'].values()): raise ValueError('residual lock differs')
 raw,_,_,_,_,dataset,geometry,_=system_arrays('ieee118_acpf'); parent=json.loads(PARENT.read_text())
 if parent['source_hashes']['dataset']!=sha(dataset) or parent['source_hashes']['geometry']!=sha(geometry): raise ValueError('source changed')
 x=((raw['q']-raw['q_mean'])/raw['q_scale']).astype(np.float32); y=((raw['z']-raw['z_mean'])/raw['z_scale']).astype(np.float32); xv=torch.as_tensor(x[raw['val'].astype(int)]); yv=torch.as_tensor(y[raw['val'].astype(int)]); rows=[]
 for seed in (0,1,2):
  folder=TRAINING/str(seed); checkpoint=folder/'checkpoint.pt'; metrics=json.loads((folder/'metrics.json').read_text())
  if metrics['manifest_sha256']!=sha(MANIFEST) or metrics['checkpoint_sha256']!=sha(checkpoint) or metrics['test_or_holdout_used_for_selection']: raise ValueError(f'checkpoint binding {seed}')
  model=network(seed,raw); job,=(j for j in m['jobs'] if j['seed']==seed)
  if state_sha(model.state_dict())!=job['initial_backbone_sha256']: raise ValueError(f'initial state {seed}')
  model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True); model.float().eval()
  with torch.no_grad(): value=float(np.mean([((model(xv[i:i+256])-yv[i:i+256]).square().mean().item()) for i in range(0,len(xv),256)]))
  if abs(value-metrics['best_validation_mse'])>2e-8: raise ValueError(f'validation {seed}')
  rows.append({'seed':seed,'validation_mse':value,'best_epoch':metrics['best_epoch'],'extra_residual_calls':metrics['extra_residual_calls'],'checkpoint_sha256':sha(checkpoint)})
 report={'status':'PASS_E06_IEEE_RESIDUAL_V9_VALIDATION_REPLAY_HOLDOUT_UNREAD','jobs':len(rows),'rows':rows,'test_or_holdout_used_for_selection':False,'source_hashes':{'manifest':sha(MANIFEST),'holdout':sha(HOLDOUT),'quality':sha(QUALITY),'verifier':sha(Path(__file__))}}; output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(report,indent=2)+'\n'); return report
def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,required=True); args=parser.parse_args(); r=verify(args.out.resolve()); print(json.dumps({'status':r['status'],'jobs':r['jobs']},indent=2))
if __name__=='__main__': main()
