"""Evaluate original independent PINN, PINN+GA-NAR and matched generic."""
from __future__ import annotations
import argparse,json,math,statistics
from pathlib import Path
import numpy as np,torch
from ganar.systems import make_system
from rebuttal.independent_pinn_ieee_v10 import IndependentPINN,IndependentPINNWithGANR
from rebuttal.run_independent_pinn_generic_v12 import MANIFEST,ROOT
from rebuttal.run_e06_joint_operator import sha,system_arrays
HOLDOUT=ROOT/"configs/gypj_e06_independent_pinn_generic_holdout_locked_v12.json"; LABELS=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_GENERIC_HOLDOUT_V12/labels.npz"; ORIGINAL=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_V10"; GANR=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_GANAR_V11"; GENERIC=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_GENERIC_V12"; VARIANTS=('independent_pinn','independent_pinn_ganar','independent_pinn_generic')
def check():
 m=json.loads(MANIFEST.read_text()); h=json.loads(HOLDOUT.read_text()); q=json.loads((LABELS.with_name('label_quality.json')).read_text())
 if m['status']!='LOCKED_E06_INDEPENDENT_PINN_GENERIC_V12' or h['status']!='LOCKED_INDEPENDENT_PINN_GENERIC_HOLDOUT_UNEVALUATED' or q['manifest_sha256']!=sha(HOLDOUT) or q['labels_sha256']!=sha(LABELS) or any(q['exact_input_overlaps'].values()): raise ValueError('generic pair lock invalid')
 raw,_,_,_,proj,dataset,geometry,_=system_arrays('ieee118_acpf'); parent=json.loads((ROOT/"configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json").read_text())
 if parent['source_hashes']['dataset']!=sha(dataset) or parent['source_hashes']['geometry']!=sha(geometry): raise ValueError('source changed')
 return raw,proj
def evaluate(out:Path):
 raw,proj=check()
 with np.load(LABELS,allow_pickle=False) as d:q,z=d['q'],d['z']
 ret=raw['retained_output_indices'].astype(int); rem=raw['removed_output_indices'].astype(int); target=(z[:,ret]-raw['z_mean'])/raw['z_scale']; x=(q-raw['q_mean'])/raw['q_scale']; fixed=raw['fixed_output_values']; physical=make_system('ieee118_acpf'); out.mkdir(parents=True); rows=[]
 for v in VARIANTS:
  for s in (0,1,2):
   if v=='independent_pinn': folder=ORIGINAL/str(s); checkpoint=folder/'checkpoint.pt'; model=IndependentPINN()
   elif v=='independent_pinn_ganar': folder=GANR/str(s); checkpoint=folder/'checkpoint.pt'; model=IndependentPINNWithGANR(proj)
   else: folder=GENERIC/str(s); checkpoint=folder/'checkpoint.pt'; model=IndependentPINNWithGANR(proj)
   metrics=json.loads((folder/'metrics.json').read_text()); model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True); model.double().eval()
   with torch.no_grad(): pred=np.concatenate([model(torch.as_tensor(part,dtype=torch.float64)).numpy() for part in np.array_split(x,math.ceil(len(x)/256))])
   state=np.empty((len(q),z.shape[1])); state[:,ret]=pred*raw['z_scale']+raw['z_mean']; state[:,rem]=fixed; residual=np.asarray([np.linalg.norm(physical.residual(a,b))/math.sqrt(physical.state_dimension) for a,b in zip(state,q)])
   rows.append({'variant':v,'seed':s,'standardized_mse':float(np.mean((pred-target)**2)),'physical_residual_mean':float(residual.mean()),'trainable_parameters':metrics['trainable_parameters'],'extra_residual_calls':metrics.get('extra_residual_calls',0)})
 summaries={}
 for v in VARIANTS:
  g=[r for r in rows if r['variant']==v]; summaries[v]={'mse_mean':statistics.mean(r['standardized_mse'] for r in g),'mse_sample_sd':statistics.stdev(r['standardized_mse'] for r in g),'residual_mean':statistics.mean(r['physical_residual_mean'] for r in g),'residual_sample_sd':statistics.stdev(r['physical_residual_mean'] for r in g),'trainable_parameters':g[0]['trainable_parameters'],'extra_residual_calls':g[0]['extra_residual_calls']}
 report={'status':'E06_INDEPENDENT_PINN_GENERIC_V12_HOLDOUT_EVALUATED_EXPLORATORY','holdout_count':len(q),'rows':rows,'summaries':summaries,'test_or_holdout_used_for_selection':False,'source_hashes':{'manifest':sha(MANIFEST),'holdout':sha(HOLDOUT),'labels':sha(LABELS),'code':sha(Path(__file__))}}; (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n'); return report
def main():
 p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); r=evaluate(a.out.resolve()); print(json.dumps({'status':r['status'],'summaries':r['summaries']},indent=2))
if __name__=='__main__': main()
