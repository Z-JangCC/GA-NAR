"""Run the three locked residual-control jobs."""

from __future__ import annotations
import json,os,subprocess,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from rebuttal.run_e06_joint_operator import ROOT,sha
MANIFEST=ROOT/"configs/gypj_e06_ieee_residual_control_locked_v9.json"; HOLDOUT=ROOT/"configs/gypj_e06_ieee_residual_holdout_locked_v9.json"; QUALITY=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_RESIDUAL_HOLDOUT_V9/label_quality.json"; OUTPUT=ROOT/"rebuttal_runs/E06_GYPJ_IEEE_RESIDUAL_CONTROL_V9"; GPUS=(1,2,3)
def run(seed,gpu):
    env=os.environ.copy(); env["PYTHONPATH"]=f"{ROOT}:{ROOT.parent.parent}:{env.get('PYTHONPATH','')}"; env["CUBLAS_WORKSPACE_CONFIG"]=':4096:8'; command=[sys.executable,'-m','rebuttal.run_e06_ieee_residual_control_v9','--manifest',str(MANIFEST),'--out',str(OUTPUT),'--seed',str(seed),'--device',f'cuda:{gpu}']; log=OUTPUT/'_logs'/f'{seed}.log';
    with log.open('w') as stream: result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
    if result.returncode: raise RuntimeError(f'residual seed {seed} failed: {log}')
    print(f'DONE residual/{seed}',flush=True)
def main():
    manifest,holdout,quality=(json.loads(p.read_text()) for p in (MANIFEST,HOLDOUT,QUALITY))
    if manifest['status']!='LOCKED_E06_IEEE_SOFTPLUS_RESIDUAL_CONTROL_V9' or holdout['status']!='LOCKED_IEEE_RESIDUAL_CONTROL_HOLDOUT_UNEVALUATED' or quality['manifest_sha256']!=sha(HOLDOUT) or any(quality['exact_input_overlaps'].values()): raise ValueError('residual lock invalid')
    (OUTPUT/'_logs').mkdir(parents=True,exist_ok=True); errors=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed(pool.submit(run,s,g) for s,g in zip((0,1,2),GPUS)):
            try: future.result()
            except Exception as exc: errors.append(str(exc))
    if errors: raise RuntimeError(str(errors))
    print('PASS three residual jobs',flush=True)
if __name__=='__main__': main()
