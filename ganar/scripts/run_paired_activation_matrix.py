from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

SYSTEMS=("ieee118_acpf","kuramoto64","nonlinear_heat_fem")
ACTIVATIONS=("relu","gelu","silu","swiglu")
CANDIDATES=("O03","O06","O11","O13","O14","O15","O16","O17","O18")
SEEDS=(0,1,2)

def _run_tasks(tasks, gpus, logs_dir, stage):
    pending=list(tasks); running={}; failures=[]
    logs_dir.mkdir(parents=True,exist_ok=True)
    while pending or running:
        for gpu in gpus:
            if not pending or gpu in running: continue
            task=pending.pop(0); tag=task[task.index("--system")+1]+"_"+task[task.index("--activation")+1]+"_"+task[task.index("--method")+1]+"_s"+task[task.index("--seed")+1]
            if "--candidate" in task: tag += "_"+task[task.index("--candidate")+1]
            log=(logs_dir/f"{stage}_{tag}.log").open("w")
            env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]=str(gpu);env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8";env["PYTHONPATH"]=".";env["OMP_NUM_THREADS"]="4";env["MKL_NUM_THREADS"]="4"
            p=subprocess.Popen([sys.executable,"-m","ganar.scripts.paired_activation_experiment",*task],stdout=log,stderr=subprocess.STDOUT,env=env)
            running[gpu]=(p,log,tag)
        time.sleep(1)
        for gpu,(p,log,tag) in list(running.items()):
            code=p.poll()
            if code is not None:
                log.close();del running[gpu]
                print(f"{stage}: {'OK' if code==0 else 'FAIL'} gpu={gpu} {tag}",flush=True)
                if code: failures.append((tag,code))
    if failures: raise RuntimeError(f"{stage} failures: {failures[:10]}")

def _task(system,activation,method,seed,**extra):
    args=["--system",system,"--activation",activation,"--method",method,"--seed",str(seed),"--epochs","400"]
    for k,v in extra.items():
        args.extend(["--"+k.replace("_","-"),str(v)])
    return args

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--gpus",default="0,1,2,3,4,5,6,7");ap.add_argument("--mode",choices=["selection","final","all"],default="all");ap.add_argument("--root",default="optimization_outputs/paired_activation");a=ap.parse_args();gpus=[int(x) for x in a.gpus.split(",") if x]
    root=Path(a.root);logs=root/"logs";root.mkdir(parents=True,exist_ok=True)
    if a.mode in ("selection","all"):
        baseline_tasks=[_task(s,act,"baseline",seed,output_root=str(root))+["--validation-only"] for s in SYSTEMS for act in ACTIVATIONS for seed in SEEDS]
        _run_tasks(baseline_tasks,gpus,logs,"select_baseline")
        candidate_tasks=[]
        for s in SYSTEMS:
            for act in ACTIVATIONS:
                for cand in CANDIDATES:
                    for seed in SEEDS:
                        ckpt=root/"selection"/s/act/"baseline"/"O03"/str(seed)/"checkpoint.pt"
                        if not ckpt.exists():
                            raise FileNotFoundError(f"missing baseline checkpoint before GA-LW selection: {ckpt}")
                        candidate_tasks.append(_task(s,act,"ga_nar_lw",seed,candidate=cand,baseline_checkpoint=ckpt,output_root=str(root))+["--validation-only"])
        _run_tasks(candidate_tasks,gpus,logs,"select_ga_lw")
        selected={}
        for s in SYSTEMS:
            selected[s]={}
            for act in ACTIVATIONS:
                means={}
                for cand in CANDIDATES:
                    rows=[]
                    for seed in SEEDS:
                        p=root/"selection"/s/act/"ga_nar_lw"/cand/str(seed)/"metrics.json"
                        rows.append(json.loads(p.read_text())["best_val"])
                    means[cand]=float(np.mean(rows))
                selected[s][act]=min(means,key=means.get)
                print(f"LOCK {s} {act} {selected[s][act]} val_mean={means[selected[s][act]]:.10g}",flush=True)
        (root/"selected_designs.json").write_text(json.dumps({"protocol":"ganar-paired-activation-v1","candidate_set":CANDIDATES,"selection_metric":"mean validation MSE across seeds","test_access_during_selection":False,"selected":selected},indent=2))
    if a.mode in ("final","all"):
        selected=json.loads((root/"selected_designs.json").read_text())["selected"]
        final_tasks=[]
        for s in SYSTEMS:
            for act in ACTIVATIONS:
                cand=selected[s][act]
                for seed in SEEDS:
                    final_tasks.append((s,act,"baseline",seed,"O03"))
                    final_tasks.append((s,act,"ga_nar_lw",seed,cand))
        # Final evaluation consumes selected validation checkpoints and test only in evaluator.
        def launch_final():
            # Use an evaluation module for frozen checkpoints; avoid retraining.
            pending=list(final_tasks);running={};fail=[]
            while pending or running:
                for gpu in gpus:
                    if not pending or gpu in running:continue
                    s,act,method,seed,cand=pending.pop(0);tag=f"{s}_{act}_{method}_{cand}_s{seed}";log=(logs/f"final_{tag}.log").open("w")
                    env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]=str(gpu);env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8";env["PYTHONPATH"]=".";env["OMP_NUM_THREADS"]="4";env["MKL_NUM_THREADS"]="4"
                    cmd=[sys.executable,"-m","ganar.scripts.evaluate_paired_activation_checkpoint","--system",s,"--activation",act,"--method",method,"--seed",str(seed),"--candidate",cand]
                    p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env);running[gpu]=(p,log,tag)
                time.sleep(1)
                for gpu,(p,log,tag) in list(running.items()):
                    code=p.poll()
                    if code is not None:
                        log.close();del running[gpu];print(f"final: {'OK' if code==0 else 'FAIL'} gpu={gpu} {tag}",flush=True)
                        if code:fail.append((tag,code))
            if fail:raise RuntimeError(f"final failures: {fail[:10]}")
        launch_final()
    if a.mode=="all":
        rows=[]
        for s in SYSTEMS:
            for act in ACTIVATIONS:
                paired=[]
                for method in ("baseline","ga_nar_lw"):
                    ms=[]
                    for seed in SEEDS:
                        p=root/"final"/s/act/method/str(seed)/"metrics.json";d=json.loads(p.read_text());ms.append(float(d["mse_std"]));rows.append(d)
                    paired.append((float(np.mean(ms)),float(np.std(ms,ddof=1))))
                print(f"RESULT {s} {act}: baseline={paired[0][0]:.9g}+/-{paired[0][1]:.4g}; GA-NAR-LW={paired[1][0]:.9g}+/-{paired[1][1]:.4g}",flush=True)
        (root/"final_paired_results.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":main()
