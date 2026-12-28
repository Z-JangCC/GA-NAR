from __future__ import annotations
import argparse,json,os,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
MATRIX={"ieee118_acpf":["pm_relu","pm_swiglu","ganr_pred","ganr_int","ganr_alloc","ganar","ganar_randproj","ganar_uniformdepth","ganar_prebackbone"],"kuramoto64":["pm_swiglu","ganar"],"nonlinear_heat_fem":["pm_swiglu","ganar","fno"]}
def job(spec,gpu,epochs,force=False):
    system,model,seed=spec; out=Path('outputs')/system/model/str(seed); out.mkdir(parents=True,exist_ok=True); metric=out/'metrics.json'
    if metric.exists() and not force:
        cached=json.loads(metric.read_text())
        if 'train' in cached: return cached
    env=os.environ.copy(); env.update({'CUDA_VISIBLE_DEVICES':str(gpu),'GANAR_DEVICE':'cuda','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    log=Path('artifacts/logs')/f'{system}_{model}_{seed}.log'; log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as fh:
        p=subprocess.run([str(Path('.venv/bin/python')),'-m','ganar.scripts.train_one','--system',system,'--model',model,'--seed',str(seed),'--epochs',str(epochs)],env=env,stdout=fh,stderr=subprocess.STDOUT)
    if p.returncode!=0: return {'system':system,'model':model,'seed':seed,'status':'failed','log':str(log)}
    return json.loads(metric.read_text())
def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=400);p.add_argument('--system',default='all');p.add_argument('--models',default=None,help='comma-separated model names');p.add_argument('--max-workers',type=int,default=8);p.add_argument('--gpu-ids',default=None,help='comma-separated physical GPU ids');p.add_argument('--force',action='store_true');a=p.parse_args(); systems=list(MATRIX) if a.system=='all' else [a.system]; requested=set(a.models.split(',')) if a.models else None; specs=[(s,m,seed) for s in systems for m in MATRIX[s] if requested is None or m in requested for seed in (0,1,2)]; rows=[]
    gpu_ids=[int(x) for x in a.gpu_ids.split(',')] if a.gpu_ids else list(range(a.max_workers))
    if not gpu_ids: raise ValueError('at least one GPU id is required')
    with ThreadPoolExecutor(max_workers=a.max_workers) as ex:
        fut=[ex.submit(job,spec,gpu_ids[i%len(gpu_ids)],a.epochs,a.force) for i,spec in enumerate(specs)]
        for f in as_completed(fut): rows.append(f.result()); print(rows[-1].get('system'),rows[-1].get('model'),rows[-1].get('seed'),rows[-1].get('status'),flush=True)
    # A filtered rerun (``--models``/``--system``) must update only the
    # requested keys rather than erasing the rest of the registered matrix.
    all_runs_path=Path('outputs/all_runs.json')
    existing=json.loads(all_runs_path.read_text()) if all_runs_path.exists() else []
    merged={(r.get('system'),r.get('model'),r.get('seed')):r for r in existing}
    merged.update({(r.get('system'),r.get('model'),r.get('seed')):r for r in rows})
    all_runs_path.write_text(json.dumps(sorted(merged.values(),key=lambda x:(x.get('system',''),x.get('model',''),x.get('seed',-1))),indent=2,default=str))
if __name__=='__main__':main()
