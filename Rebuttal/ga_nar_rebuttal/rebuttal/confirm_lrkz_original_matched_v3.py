"""Fresh original-distribution evaluation of matched local-supervision arms."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.local_physics_attribution import (
    ExactLocalAnchorAdapter, CompactLocalAnchorAdapter, load_assets,
)
from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from ganar_lw_independent.physics_torch_kuramoto import KuramotoTorchResidual
from ganar_lw_independent.physics_torch_powerflow import PowerFlowTorchResidual
from rebuttal.confirm_centered_ieee_original_v1 import _solve_chunk as ieee_solve_chunk
from rebuttal.prepare_local_physical_stress_v1 import _solve_chunk as other_solve_chunk


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fresh_data(system_name, count, seed):
    rng = np.random.default_rng(seed)
    physics = make_system(system_name)
    if system_name == "ieee118_acpf":
        q = rng.uniform(.85,1.15,(count,1)) * (1+rng.uniform(-.05,.05,(count,99)))
        with ProcessPoolExecutor(max_workers=16) as pool:
            z = np.concatenate(list(pool.map(ieee_solve_chunk,np.array_split(q,16))))
    elif system_name == "kuramoto64":
        z = rng.uniform(-.3,.3,(count,63))
        q = np.stack([physics.parameter_from_state(state) for state in z])
    else:
        q = rng.uniform(-1,1,(count,16))
        with ProcessPoolExecutor(max_workers=16) as pool:
            z = np.concatenate(list(pool.map(other_solve_chunk,
                    [(system_name,part) for part in np.array_split(q,16)])))
    residual = np.asarray([np.linalg.norm(physics.residual(state,param))
                           for state,param in zip(z,q)])
    if not np.isfinite(residual).all() or residual.max() > 1e-8:
        raise ValueError(f"invalid fresh physical solution: {system_name}")
    return q,z,float(residual.max())


def evaluate(root, config_path, system_name, out):
    config=json.loads(config_path.read_text())
    if (config["protocol"] not in ("LRKZ_MATCHED_LOCAL_SUPERVISION_FRESH_V3",
                                    "LRKZ_LOW_LABEL_FRESH_V4",
                                    "LRKZ_KURAMOTO_SMOOTH_FRESH_V4",
                                    "LRKZ_KURAMOTO_RANK3_STATE_FRESH_V4",
                                    "LRKZ_HEAT_SWIGLU_FRESH_V4",
                                    "LRKZ_HEAT_SILU_FRESH_V4") or
            config["status"] != "LOCKED_BEFORE_FRESH_INPUT_GENERATION"):
        raise ValueError("fresh test protocol is not locked")
    setting=config["systems"][system_name]
    activation=setting.get("activation",config["activation"])
    modulation_scale=setting.get("modulation_scale",0.15)
    descriptor_input=setting.get("descriptor_input","shared")
    target_bank=setting.get("target_bank")
    variants=setting.get("variants",["physical","prediction_only"])
    if variants[:2]!=["physical","prediction_only"]:
        raise ValueError("primary paired arm order invalid")
    model_root=root/setting["model_root"]
    data,raw,_xg,_rho,_pi,projector,_gt,_gv,_anchor,_path,bank_path=load_assets(
        system_name,activation,setting["model_seeds"][0],
        root/target_bank if target_bank else None)
    q,z,truth_residual_max=fresh_data(system_name,config["fresh_test_count"],setting["seed"])
    x=torch.as_tensor((q-raw["q_mean"])/raw["q_scale"],dtype=torch.float64)
    y=(z-raw["z_mean"])/raw["z_scale"]
    residual_cls={"ieee118_acpf":PowerFlowTorchResidual,
                  "kuramoto64":KuramotoTorchResidual,
                  "nonlinear_heat_fem":HeatFEMTorchResidual}[system_name]
    residual_fn=residual_cls(raw["z_mean"],raw["z_scale"])
    rows=[]
    vectors={"q":q,"z":z,"y":y}
    for model_seed in setting["model_seeds"]:
        pair=[]
        for variant in variants:
            folder=model_root/system_name/activation/variant/str(model_seed)
            metrics=json.loads((folder/"metrics.json").read_text())
            if (metrics["variant"]!=variant or metrics["seed"]!=model_seed or
                    metrics["epochs"]!=200 or metrics["activation"]!=activation or
                    metrics.get("modulation_scale",0.15)!=modulation_scale or
                    metrics.get("descriptor_input","shared")!=descriptor_input or
                    metrics.get("adapter_kind","full")!=setting["adapter"] or
                    metrics.get("learnable_layer_gain",False)!=setting["learnable_layer_gain"] or
                    metrics.get("solution_label_count",setting["solution_label_count"])!=
                    setting["solution_label_count"] or
                    metrics["source_sha256"]["bank"]!=sha(bank_path)):
                raise ValueError(f"model protocol mismatch: {folder}")
            _,_,_,_,_,_,_,_,anchor,anchor_path,_=load_assets(
                system_name,activation,model_seed,
                root/target_bank if target_bank else None)
            cls=ExactLocalAnchorAdapter if setting["adapter"]=="full" else CompactLocalAnchorAdapter
            model=(cls(anchor,projector,scale=modulation_scale,
                       learnable_layer_gain=setting["learnable_layer_gain"],
                       descriptor_input=descriptor_input)
                   if setting["adapter"]=="full" else cls(anchor,projector,
                                                            scale=modulation_scale))
            checkpoint=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
            model.load_state_dict(checkpoint["state_dict"],strict=True)
            model=model.double().eval()
            preds=[]; residual_sum=0.0; residual_count=0
            with torch.no_grad():
                for start in range(0,len(x),16):
                    xb=x[start:start+16]
                    pred=model(xb)
                    preds.append(pred.numpy())
                    r=residual_fn(pred,torch.as_tensor(q[start:start+16],dtype=torch.float64))
                    residual_sum+=float(r.square().sum())
                    residual_count+=r.numel()
            prediction=np.concatenate(preds)
            vectors[f"prediction_{variant}_{model_seed}"]=prediction
            row={"variant":variant,"seed":model_seed,
                 "mse":float(np.mean((prediction-y)**2)),
                 "equation_residual_rms":(residual_sum/residual_count)**.5,
                 "checkpoint_sha256":sha(folder/"checkpoint.pt"),
                 "anchor_sha256":sha(anchor_path),
                 "projector_sha256":metrics["projector_sha256"]}
            pair.append(row);rows.append(row)
        if (len({row["anchor_sha256"] for row in pair})!=1 or
                len({row["projector_sha256"] for row in pair})!=1):
            raise ValueError(f"paired source mismatch: {system_name}/{model_seed}")
    delta=[next(r for r in rows if r["variant"]=="physical" and r["seed"]==seed)["mse"]-
           next(r for r in rows if r["variant"]=="prediction_only" and r["seed"]==seed)["mse"]
           for seed in setting["model_seeds"]]
    result={"protocol":config["protocol"],"system":system_name,
            "fresh_seed":setting["seed"],"fresh_count":len(q),
            "truth_residual_max":truth_residual_max,
            "rows":rows,"paired_mse_delta":delta,
            "physical_mse_seed_wins":int(np.sum(np.asarray(delta)<0)),
            "sources":{"config":sha(config_path),"target_bank":sha(bank_path)}}
    if "shuffled" in variants:
        shuffled_delta=[next(r for r in rows if r["variant"]=="physical" and r["seed"]==seed)["mse"]-
                        next(r for r in rows if r["variant"]=="shuffled" and r["seed"]==seed)["mse"]
                        for seed in setting["model_seeds"]]
        result["paired_mse_delta_vs_shuffled"]=shuffled_delta
        result["physical_mse_seed_wins_vs_shuffled"]=int(np.sum(np.asarray(shuffled_delta)<0))
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"vectors.npz",**vectors)
    result["sources"]["vectors"]=sha(out/"vectors.npz")
    (out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--system",choices=("ieee118_acpf","kuramoto64","nonlinear_heat_fem"),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=evaluate(a.root.resolve(),a.config.resolve(),a.system,a.out.resolve())
    print(json.dumps({"system":a.system,"wins":result["physical_mse_seed_wins"],
                      "paired_mse_delta":result["paired_mse_delta"]},indent=2))


if __name__=="__main__":main()
