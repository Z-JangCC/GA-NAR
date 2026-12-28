"""Evaluate original, GA-NAR, FiLM and residual-informed controls."""
from __future__ import annotations
import argparse,json,math,statistics
from pathlib import Path
import numpy as np,torch
from ganar.systems import make_system
from rebuttal.run_e06_ieee_activation_sweep_v5 import make_variant
from rebuttal.run_e06_ieee_film_control_v8 import make_film
from rebuttal.run_e06_ieee_residual_control_v9 import MANIFEST,ROOT,network
from rebuttal.run_e06_joint_operator import sha,system_arrays
HOLDOUT=ROOT/"configs/gypj_e06_ieee_residual_holdout_locked_v9.json"; LABELS=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_RESIDUAL_HOLDOUT_V9/labels.npz"; VALIDATION=ROOT/"audits/gypj_e06_ieee_residual_v9_training_verification.json"; TRAINING=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_RESIDUAL_CONTROL_V9"; ORIGINAL=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_SWEEP_V5/softplus/original"; GANR=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_GRID_V7/0p005/physics"; FILM=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_FILM_CONTROL_V8/film"; VARIANTS=("original","ganr_scale_0p005","film","residual_control")
def source(v,s):
 if v=='original': return ROOT/"configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json",ORIGINAL/str(s)
 if v=='ganr_scale_0p005': return ROOT/"configs/gypj_e06_ieee_softplus_grid_v7_0p005_physics_locked.json",GANR/str(s)
 if v=='film': return ROOT/"configs/gypj_e06_ieee_film_control_locked_v8.json",FILM/str(s)
 return MANIFEST,TRAINING/str(s)
def model(v,s,raw,proj):
 if v=='original': return make_variant('softplus','original',s,raw,proj)
 if v=='ganr_scale_0p005':
  from rebuttal.run_e06_ieee_softplus_scale_grid_v7 import network_at
  return network_at(.005,'physics',s,raw,proj)
 if v=='film': return make_film(s,raw)
 return network(s,raw)
def check():
 m=json.loads(MANIFEST.read_text()); h=json.loads(HOLDOUT.read_text()); q=json.loads((LABELS.with_name('label_quality.json')).read_text()); v=json.loads(VALIDATION.read_text())
 if m['status']!='LOCKED_E06_IEEE_SOFTPLUS_RESIDUAL_CONTROL_V9' or v['status']!='PASS_E06_IEEE_RESIDUAL_V9_VALIDATION_REPLAY_HOLDOUT_UNREAD' or h['status']!='LOCKED_IEEE_RESIDUAL_CONTROL_HOLDOUT_UNEVALUATED' or q['manifest_sha256']!=sha(HOLDOUT) or q['labels_sha256']!=sha(LABELS) or any(q['exact_input_overlaps'].values()): raise ValueError('residual evaluation chain differs')
 raw,_,_,_,proj,dataset,geometry,_=system_arrays('ieee118_acpf'); parent=json.loads((ROOT/"configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json").read_text())
 if parent['source_hashes']['dataset']!=sha(dataset) or parent['source_hashes']['geometry']!=sha(geometry): raise ValueError('source changed')
 return raw,proj
def evaluate(output:Path):
 raw,proj=check();
 with np.load(LABELS,allow_pickle=False) as d:q,z=d['q'],d['z']
 ret=raw['retained_output_indices'].astype(int); rem=raw['removed_output_indices'].astype(int); fixed=raw['fixed_output_values']; x=(q-raw['q_mean'])/raw['q_scale']; target=(z[:,ret]-raw['z_mean'])/raw['z_scale']; physical=make_system('ieee118_acpf'); output.mkdir(parents=True); rows=[]
 for variant in VARIANTS:
  for seed in (0,1,2):
   manifest,folder=source(variant,seed); checkpoint=folder/'checkpoint.pt'; metrics=json.loads((folder/'metrics.json').read_text())
   if metrics['manifest_sha256']!=sha(manifest) or metrics['checkpoint_sha256']!=sha(checkpoint) or metrics['test_or_holdout_used_for_selection']: raise ValueError(f'checkpoint {variant}/{seed}')
   net=model(variant,seed,raw,proj); net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True); net.double().eval()
   with torch.no_grad(): pred=np.concatenate([net(torch.as_tensor(part,dtype=torch.float64)).numpy() for part in np.array_split(x,math.ceil(len(x)/256))])
   state=np.empty((len(q),z.shape[1])); state[:,ret]=pred*raw['z_scale']+raw['z_mean']; state[:,rem]=fixed; residual=np.asarray([np.linalg.norm(physical.residual(a,b))/math.sqrt(physical.state_dimension) for a,b in zip(state,q)])
   rows.append({'variant':variant,'seed':seed,'standardized_mse':float(np.mean((pred-target)**2)),'physical_residual_mean':float(residual.mean()),'trainable_parameters':metrics['trainable_parameters'],'extra_residual_calls':metrics.get('extra_residual_calls',0)})
 summaries={}
 for v in VARIANTS:
  g=[r for r in rows if r['variant']==v]; summaries[v]={'mse_mean':statistics.mean(r['standardized_mse'] for r in g),'mse_sample_sd':statistics.stdev(r['standardized_mse'] for r in g),'residual_mean':statistics.mean(r['physical_residual_mean'] for r in g),'residual_sample_sd':statistics.stdev(r['physical_residual_mean'] for r in g),'trainable_parameters':g[0]['trainable_parameters'],'extra_residual_calls':g[0]['extra_residual_calls']}
 report={'status':'E06_IEEE_RESIDUAL_V9_HOLDOUT_EVALUATED_EXPLORATORY','holdout_count':len(q),'rows':rows,'summaries':summaries,'test_or_holdout_used_for_selection':False,'source_hashes':{'manifest':sha(MANIFEST),'holdout':sha(HOLDOUT),'labels':sha(LABELS),'validation':sha(VALIDATION),'code':sha(Path(__file__))}}; (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n'); return report
def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,required=True); a=parser.parse_args(); r=evaluate(a.out.resolve()); print(json.dumps({'status':r['status'],'summaries':r['summaries']},indent=2))
if __name__=='__main__': main()
