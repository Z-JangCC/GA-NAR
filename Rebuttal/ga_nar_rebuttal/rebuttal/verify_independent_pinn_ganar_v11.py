"""Independent replay for paired independent PINN models."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from ganar.systems import make_system
from rebuttal.evaluate_independent_pinn_ganar_v11 import LABELS,VARIANTS,check
from rebuttal.independent_pinn_ieee_v10 import IndependentPINN,IndependentPINNWithGANR
from rebuttal.run_independent_pinn_ganar_v11 import MANIFEST,ROOT
from rebuttal.run_e06_joint_operator import sha
EVAL=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_GANAR_EVAL_V11"; HOLDOUT=ROOT/"configs/gypj_e06_independent_pinn_ganar_holdout_locked_v11.json"; ORIGINAL=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_V10"; GANR=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_GANAR_V11"; ORIGINAL_MANIFEST=ROOT/"configs/gypj_e06_ieee_independent_pinn_locked_v10.json"
def verify(out):
 raw,proj=check(); summary=json.loads((EVAL/'summary.json').read_text());
 if summary['status']!='E06_INDEPENDENT_PINN_GANAR_V11_HOLDOUT_EVALUATED_EXPLORATORY' or summary['source_hashes']['manifest']!=sha(MANIFEST) or summary['source_hashes']['holdout']!=sha(HOLDOUT) or summary['source_hashes']['labels']!=sha(LABELS): raise ValueError('PINN+GA-NAR summary differs')
 with np.load(LABELS,allow_pickle=False) as d:q,z=d['q'],d['z']
 ret=raw['retained_output_indices'].astype(int); rem=raw['removed_output_indices'].astype(int); x=(q-raw['q_mean'])/raw['q_scale']; target=(z[:,ret]-raw['z_mean'])/raw['z_scale']; fixed=raw['fixed_output_values']; physical=make_system('ieee118_acpf'); rows=[]
 for v in VARIANTS:
  for s in (0,1,2):
   if v=='independent_pinn': folder=ORIGINAL/str(s); checkpoint=folder/'checkpoint.pt'; model=IndependentPINN()
   else: folder=GANR/str(s); checkpoint=folder/'checkpoint.pt'; model=IndependentPINNWithGANR(proj)
   metrics=json.loads((folder/'metrics.json').read_text()); model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True); model.double().eval(); spots=[0,len(q)//2,len(q)-1]
   with torch.no_grad(): pred=np.concatenate([model(torch.as_tensor(part,dtype=torch.float64)).numpy() for part in np.array_split(x,math.ceil(len(x)/256))]); replay=model(torch.as_tensor(x[spots],dtype=torch.float64)).numpy()
   state=np.empty((len(q),z.shape[1])); state[:,ret]=pred*raw['z_scale']+raw['z_mean']; state[:,rem]=fixed; residual=np.asarray([np.linalg.norm(physical.residual(a,b))/math.sqrt(physical.state_dimension) for a,b in zip(state,q)]); mse=float(np.mean((pred-target)**2)); rmean=float(residual.mean()); err=float(np.max(np.abs(replay-pred[spots])))
   expected=next(r for r in summary['rows'] if r['variant']==v and r['seed']==s)
   if abs(mse-expected['standardized_mse'])>1e-12 or abs(rmean-expected['physical_residual_mean'])>1e-12 or err>2e-8: raise ValueError(f'replay {v}/{s}')
   rows.append({'variant':v,'seed':s,'prediction_spot_max_abs_error':err})
 report={'status':'PASS_E06_INDEPENDENT_PINN_GANAR_V11_HOLDOUT_REPLAY','jobs':len(rows),'holdout_count':len(q),'max_prediction_spot_abs_error':max(r['prediction_spot_max_abs_error'] for r in rows),'source_hashes':{'manifest':sha(MANIFEST),'holdout':sha(HOLDOUT),'evaluation':sha(EVAL/'summary.json'),'labels':sha(LABELS),'verifier':sha(Path(__file__))}}; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)+'\n'); return report
def main():
 p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); print(json.dumps(verify(a.out.resolve()),indent=2))
if __name__=='__main__': main()
