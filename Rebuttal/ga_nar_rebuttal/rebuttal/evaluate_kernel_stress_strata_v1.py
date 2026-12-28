"""Validation-only replay of all matched physical/mean stress checkpoints."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedActivation
from rebuttal.kernel_local_gate_v1 import KernelLocalGate


def _strata(root: Path, system: str, rho: np.ndarray, pi: np.ndarray):
    with np.load(root / "rebuttal_runs/LOCAL_PHYSICAL_STRESS_TARGETS_V1" /
                 system / "full_512/targets.npz",allow_pickle=False) as bank:
        train_rho,train_pi=bank["rho"],bank["pi"][:,0]
    rmean,pmean=train_rho.mean(),train_pi.mean()
    score=((rho-rmean)/train_rho.std())**2+((pi[:,0]-pmean)/train_pi.std())**2
    bank_score=((train_rho-rmean)/train_rho.std())**2+((train_pi-pmean)/train_pi.std())**2
    return {
        "rho_below_train_q25":rho<=np.quantile(train_rho,.25),
        "rho_above_train_q75":rho>=np.quantile(train_rho,.75),
        "rho_deviation_above_train_q75":abs(rho-rmean)>=np.quantile(abs(train_rho-rmean),.75),
        "pi_deviation_above_train_q75":abs(pi[:,0]-pmean)>=np.quantile(abs(train_pi-pmean),.75),
        "joint_standardized_deviation_above_train_q75":score>=np.quantile(bank_score,.75),
    }


def _prediction(folder: Path, metric: dict, x: np.ndarray, m: int):
    state=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
    fit={"basis":state["basis"].numpy(),
         "feature_mean":state["feature_mean"].numpy(),
         "feature_scale":state["feature_scale"].numpy(),
         "centers":state["centers"].numpy(),
         "target_mean":state["target_mean"].numpy(),
         "dual_physical":state["dual"].numpy(),
         "gamma":metric["controller_gamma"],
         "absolute":metric["system"]=="kuramoto64"}
    anchor=MatchedActivation(x.shape[1],m,metric["activation"])
    model=KernelLocalGate(anchor,fit,metric["variant"]=="physical",
                          metric["scale"],(metric["rho_gain"],metric["pi_gain"]))
    model.load_state_dict(state,strict=True)
    model=model.double().eval()
    with torch.no_grad():
        return model(torch.as_tensor(x,dtype=torch.float64)).numpy()


def run(root: Path, out: Path):
    config_path=root/"configs/local_physical_stress_strata_v1.json"
    config=json.loads(config_path.read_text())
    if config["protocol"]!="LOCAL_PHYSICAL_STRESS_STRATA_V1" or not config["no_test_inputs_or_labels"]:
        raise ValueError("strata protocol invalid")
    runs=root/"rebuttal_runs/KERNEL_LOCAL_STRESS_VALIDATION_V1/runs"
    grouped=defaultdict(dict)
    for path in runs.glob("*/*/*/*/*/metrics.json"):
        metric=json.loads(path.read_text())
        key=(metric["system"],metric["scale"],metric["rho_gain"],
             metric["pi_gain"],metric["seed"])
        grouped[key][metric["variant"]]=(path.parent,metric)
    rows=[]
    for key,arms in sorted(grouped.items()):
        if set(arms)!={"physical","physical_mean"}:
            continue
        system,scale,rho_gain,pi_gain,seed=key
        path=root/"rebuttal_runs/LOCAL_PHYSICAL_STRESS_VALIDATION_TARGETS_V1"/system/"targets.npz"
        if not path.exists():
            continue
        with np.load(path,allow_pickle=False) as target:
            x,y,rho,pi=(target[k] for k in ("x","y","rho","pi"))
        masks=_strata(root,system,rho,pi)
        predictions={variant:_prediction(folder,metric,x,y.shape[1])
                     for variant,(folder,metric) in arms.items()}
        error={name:np.mean((pred-y)**2,axis=1) for name,pred in predictions.items()}
        for stratum,mask in {"full":np.ones(len(x),dtype=bool),**masks}.items():
            if mask.sum()<config["minimum_validation_samples"]:
                continue
            rows.append({"system":system,"scale":scale,"rho_gain":rho_gain,
                         "pi_gain":pi_gain,"seed":seed,"stratum":stratum,
                         "n":int(mask.sum()),
                         "physical_mse":float(error["physical"][mask].mean()),
                         "physical_mean_mse":float(error["physical_mean"][mask].mean()),
                         "physical_minus_mean_mse":float((error["physical"]-error["physical_mean"])[mask].mean())})
    out.parent.mkdir(parents=True,exist_ok=True)
    result={"protocol":config["protocol"],"validation_only":True,
            "matched_checkpoint_pairs":sum(set(v)=={"physical","physical_mean"} for v in grouped.values()),
            "rows":rows}
    out.write_text(json.dumps(result,indent=2)+"\n")
    for key in sorted({(r["system"],r["scale"],r["rho_gain"],r["pi_gain"],r["stratum"])
                       for r in rows}):
        part=[r for r in rows if (r["system"],r["scale"],r["rho_gain"],
                                  r["pi_gain"],r["stratum"])==key]
        if len(part)==3 or key[-1]=="full":
            print(key,"nseed",len(part),"deltas",[round(r["physical_minus_mean_mse"],9) for r in part])
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.out.resolve())


if __name__=="__main__":main()
