from __future__ import annotations
import argparse,json,os,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=400);p.add_argument('--workers',type=int,default=8);a=p.parse_args(); jobs=[(c,s) for c in ('O01','O02','O03','O04','O05','O06') for s in (0,1,2)];
 def run(item):
  idx,(c,s)=item; out=Path('optimization_outputs/search')/c/str(s);out.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env.update({'GANAR_DEVICE':'cuda','CUDA_VISIBLE_DEVICES':str((2,5,6,7)[idx%4]),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});log=Path('artifacts/logs')/f'optimization_{c}_{s}.log';
  with log.open('w') as fh: rc=subprocess.run([str(Path('.venv/bin/python')),'-m','ganar.scripts.optimization_search_one','--candidate',c,'--seed',str(s),'--epochs',str(a.epochs)],env=env,stdout=fh,stderr=subprocess.STDOUT)
  return c,s,rc.returncode
 with ThreadPoolExecutor(max_workers=a.workers) as ex:
  for fut in as_completed([ex.submit(run,item) for item in enumerate(jobs)]): print(fut.result(),flush=True)
 rows=[]
 for c,s in jobs:
  mp=Path('optimization_outputs/search')/c/str(s)/'metrics.json'
  if mp.exists():
   d=json.loads(mp.read_text()); rows.append({'candidate':c,'seed':s,'status':'completed','best_val':d['best_val'],'best_epoch':d['best_epoch']})
  else: rows.append({'candidate':c,'seed':s,'status':'failed'})
 Path('optimization_outputs/search_summary.json').write_text(json.dumps(rows,indent=2)); summary={c:float(sum(r['best_val'] for r in rows if r['candidate']==c and r['status']=='completed')/3) if sum(r['candidate']==c and r['status']=='completed' for r in rows)==3 else float('inf') for c in ('O01','O02','O03','O04','O05','O06')}; winner=min(summary,key=lambda c:(summary[c],c)); Path('optimization_outputs/selected_candidate.json').write_text(json.dumps({'candidate':winner,'mean_validation_mse':summary[winner],'candidate_means':summary,'rows':rows},indent=2));print(json.dumps({'winner':winner,'means':summary},indent=2))
if __name__=='__main__':main()
