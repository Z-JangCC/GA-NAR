"""Independent replay for the standalone PINN method series."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from ganar.systems import make_system
from rebuttal.evaluate_independent_pinn_ieee_v10 import LABELS,VARIANTS,check,make_model,source
from rebuttal.independent_pinn_ieee_v10 import MANIFEST,ROOT
from rebuttal.run_e06_joint_operator import sha
EVALUATION=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_EVAL_V10"; HOLDOUT=ROOT/"configs/gypj_e06_ieee_independent_pinn_holdout_locked_v10.json"
def verify(out:Path):
 raw,proj=check(); summary=json.loads((EVALUATION/'summary.json').read_text())
 if summary['status']!='E06_INDEPENDENT_PINN_V10_HOLDOUT_EVALUATED_EXPLORATORY' or summary['source_hashes']['manifest']!=sha(MANIFEST) or summary['source_hashes']['holdout']!=sha(HOLDOUT) or summary['source_hashes']['labels']!=sha(LABELS) or summary['test_or_holdout_used_for_selection']: raise ValueError('PINN summary differs')
 with np.load(LABELS,allow_pickle=False) as d:q,z=d['q'],d['z']
 ret=raw['retained_output_indices'].astype(int); rem=raw['removed_output_indices'].astype(int); x=(q-raw['q_mean'])/raw['q_scale']; target=(z[:,ret]-raw['z_mean'])/raw['z_scale']; fixed=raw['fixed_output_values']; physical=make_system('ieee118_acpf'); rows=[]
 for variant in VARIANTS:
  for seed in (0,1,2):
   manifest,folder=source(variant,seed); checkpoint=folder/'checkpoint.pt'; metrics=json.loads((folder/'metrics.json').read_text()); expected,=(r for r in summary['rows'] if r['variant']==variant and r['seed']==seed)
   if metrics['checkpoint_sha256']!=sha(checkpoint) or expected['checkpoint_sha256']!=sha(checkpoint) or metrics['test_or_holdout_used_for_selection']: raise ValueError(f'PINN checkpoint {variant}/{seed}')
   vectors=EVALUATION/variant/str(seed)/'vectors.npz'
   if expected['vectors_sha256']!=sha(vectors): raise ValueError(f'PINN vectors {variant}/{seed}')
   with np.load(vectors,allow_pickle=False) as saved: pred,state,residual=saved['prediction_std'],saved['physical_prediction'],saved['residual_per_sample']
   net=make_model(variant,seed,raw,proj); net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True); net.double().eval(); spots=[0,len(q)//2,len(q)-1]
   with torch.no_grad(): replay=net(torch.as_tensor(x[spots],dtype=torch.float64)).numpy()
   pred_error=float(np.max(np.abs(replay-pred[spots]))); mse=float(np.mean((pred-target)**2)); rmean=float(residual.mean())
   if abs(mse-expected['standardized_mse'])>1e-12 or abs(rmean-expected['physical_residual_mean'])>1e-12 or pred_error>2e-8: raise ValueError(f'PINN replay {variant}/{seed}')
   rows.append({'variant':variant,'seed':seed,'standardized_mse':mse,'physical_residual_mean':rmean,'prediction_spot_max_abs_error':pred_error})
 report={'status':'PASS_E06_INDEPENDENT_PINN_V10_HOLDOUT_REPLAY','jobs':len(rows),'holdout_count':len(q),'max_prediction_spot_abs_error':max(r['prediction_spot_max_abs_error'] for r in rows),'test_or_holdout_used_for_selection':False,'source_hashes':{'manifest':sha(MANIFEST),'holdout':sha(HOLDOUT),'evaluation':sha(EVALUATION/'summary.json'),'labels':sha(LABELS),'verifier':sha(Path(__file__))}}; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)+'\n'); return report
def main():
 p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); r=verify(a.out.resolve()); print(json.dumps(r,indent=2))
if __name__=='__main__': main()
