"""Run the three independent PINN MLP jobs."""
from __future__ import annotations
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from rebuttal.run_e06_joint_operator import ROOT, sha
MANIFEST=ROOT/"configs/gypj_e06_ieee_independent_pinn_locked_v10.json"; HOLDOUT=ROOT/"configs/gypj_e06_ieee_independent_pinn_holdout_locked_v10.json"; QUALITY=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_HOLDOUT_V10/label_quality.json"; OUTPUT=ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_V10"; GPUS=(1,2,3)
def run(seed,gpu):
 env=os.environ.copy(); env["PYTHONPATH"]=f"{ROOT}:{ROOT.parent.parent}:{env.get('PYTHONPATH','')}"; env["CUBLAS_WORKSPACE_CONFIG"]=':4096:8'; cmd=[sys.executable,'-m','rebuttal.independent_pinn_ieee_v10','--manifest',str(MANIFEST),'--out',str(OUTPUT),'--seed',str(seed),'--device',f'cuda:{gpu}']; log=OUTPUT/'_logs'/f'{seed}.log'
 with log.open('w') as stream: result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
 if result.returncode: raise RuntimeError(f'PINN seed {seed} failed: {log}')
 print(f'DONE independent_pinn/{seed}',flush=True)
def main():
 manifest,holdout,quality=(json.loads(p.read_text()) for p in (MANIFEST,HOLDOUT,QUALITY))
 if manifest['status']!='LOCKED_E06_INDEPENDENT_PINN_MLP_V10' or holdout['status']!='LOCKED_INDEPENDENT_PINN_HOLDOUT_UNEVALUATED' or quality['manifest_sha256']!=sha(HOLDOUT) or any(quality['exact_input_overlaps'].values()): raise ValueError('PINN lock invalid')
 (OUTPUT/'_logs').mkdir(parents=True,exist_ok=True); errors=[]
 with ThreadPoolExecutor(max_workers=3) as pool:
  for future in as_completed(pool.submit(run,s,g) for s,g in zip((0,1,2),GPUS)):
   try: future.result()
   except Exception as exc: errors.append(str(exc))
 if errors: raise RuntimeError(str(errors))
 print('PASS three independent PINN jobs',flush=True)
if __name__=='__main__': main()
