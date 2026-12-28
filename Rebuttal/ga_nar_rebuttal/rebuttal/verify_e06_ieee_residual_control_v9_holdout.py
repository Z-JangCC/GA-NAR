"""Independent replay for the residual-informed V9 matrix."""
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
import numpy as np,torch
from ganar.systems import make_system
from rebuttal.evaluate_e06_ieee_residual_control_v9 import LABELS,VARIANTS,check,model,source
from rebuttal.run_e06_ieee_residual_control_v9 import MANIFEST,ROOT
from rebuttal.run_e06_joint_operator import sha
EVALUATION=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_RESIDUAL_EVAL_V9"; HOLDOUT=ROOT/"configs/gypj_e06_ieee_residual_holdout_locked_v9.json"; VALIDATION=ROOT/"audits/gypj_e06_ieee_residual_v9_training_verification.json"
def verify(out:Path,table:Path):
 raw,proj=check(); summary=json.loads((EVALUATION/'summary.json').read_text())
 if summary['status']!='E06_IEEE_RESIDUAL_V9_HOLDOUT_EVALUATED_EXPLORATORY' or summary['source_hashes']['manifest']!=sha(MANIFEST) or summary['source_hashes']['holdout']!=sha(HOLDOUT) or summary['source_hashes']['labels']!=sha(LABELS) or summary['source_hashes']['validation']!=sha(VALIDATION) or summary['test_or_holdout_used_for_selection']: raise ValueError('residual summary differs')
 with np.load(LABELS,allow_pickle=False) as d:q,z=d['q'],d['z']
 ret=raw['retained_output_indices'].astype(int); rem=raw['removed_output_indices'].astype(int); target=(z[:,ret]-raw['z_mean'])/raw['z_scale']; x=(q-raw['q_mean'])/raw['q_scale']; fixed=raw['fixed_output_values']; physical=make_system('ieee118_acpf'); rows=[]; max_prediction_error=0.0
 for variant in VARIANTS:
  for seed in (0,1,2):
   manifest,folder=source(variant,seed); checkpoint=folder/'checkpoint.pt'; metrics=json.loads((folder/'metrics.json').read_text()); expected,=(r for r in summary['rows'] if r['variant']==variant and r['seed']==seed)
   if metrics['manifest_sha256']!=sha(manifest) or metrics['checkpoint_sha256']!=sha(checkpoint) or expected['trainable_parameters']!=metrics['trainable_parameters'] or metrics['test_or_holdout_used_for_selection']: raise ValueError(f'checkpoint {variant}/{seed}')
   net=model(variant,seed,raw,proj); net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True); net.double().eval()
   with torch.no_grad(): pred=np.concatenate([net(torch.as_tensor(part,dtype=torch.float64)).numpy() for part in np.array_split(x,math.ceil(len(x)/256))])
   state=np.empty((len(q),z.shape[1])); state[:,ret]=pred*raw['z_scale']+raw['z_mean']; state[:,rem]=fixed; residual=np.asarray([np.linalg.norm(physical.residual(a,b))/math.sqrt(physical.state_dimension) for a,b in zip(state,q)]); mse=float(np.mean((pred-target)**2)); rmean=float(residual.mean())
   spots=[0,len(q)//2,len(q)-1]
   with torch.no_grad(): replay=net(torch.as_tensor(x[spots],dtype=torch.float64)).numpy()
   prediction_error=float(np.max(np.abs(replay-pred[spots]))); max_prediction_error=max(max_prediction_error,prediction_error)
   if abs(mse-expected['standardized_mse'])>1e-12 or abs(rmean-expected['physical_residual_mean'])>1e-12: raise ValueError(f'metric replay {variant}/{seed}')
   rows.append({'variant':variant,'seed':seed,'standardized_mse':mse,'physical_residual_mean':rmean,'trainable_parameters':metrics['trainable_parameters'],'extra_residual_calls':metrics.get('extra_residual_calls',0),'checkpoint_sha256':sha(checkpoint),'prediction_spot_max_abs_error':prediction_error})
 if len(rows)!=12: raise ValueError('incomplete residual matrix')
 cols=('variant','seed','standardized_mse','physical_residual_mean','trainable_parameters','extra_residual_calls','checkpoint_sha256','prediction_spot_max_abs_error'); table.parent.mkdir(parents=True,exist_ok=True)
 with table.open('w',newline='') as stream: w=csv.DictWriter(stream,fieldnames=cols); w.writeheader(); w.writerows({k:r[k] for k in cols} for r in rows)
 report={'status':'PASS_E06_IEEE_RESIDUAL_V9_HOLDOUT_REPLAY','jobs':len(rows),'holdout_count':len(q),'max_prediction_spot_abs_error':max_prediction_error,'test_or_holdout_used_for_selection':False,'source_hashes':{'manifest':sha(MANIFEST),'validation':sha(VALIDATION),'evaluation':sha(EVALUATION/'summary.json'),'labels':sha(LABELS),'table':sha(table),'verifier':sha(Path(__file__))}}; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)+'\n'); return report
def main():
 p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--table',type=Path,required=True); a=p.parse_args(); r=verify(a.out.resolve(),a.table.resolve()); print(json.dumps(r,indent=2))
if __name__=='__main__': main()
