"""Fresh original-distribution Kuramoto/Heat confirmation for centered V99 gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.centered_v99_gate_v1 import CenteredV99Gate
from rebuttal.geometry_aligned_v99_gate_v1 import GeometryAlignedV99Gate
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.prepare_local_physical_stress_v1 import _solve_chunk


def sha(path:Path):return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_model(folder:Path,metric:dict,projector:np.ndarray,d:int,m:int):
    state=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
    fit={key:state[key].numpy() for key in
         ("basis","feature_mean","feature_scale","centers","target_mean")}
    fit["dual_physical"]=state["dual"].numpy()
    fit["gamma"]=metric["controller_gamma"]
    aligned=metric["protocol"]=="KURAMOTO_GEOMETRY_ALIGNED_V1"
    fit["absolute"]=aligned or metric.get("system")=="kuramoto64"
    base=CalibratedGANR(d,m,projector,metric.get("activation","relu"),
                        adapter_scale=.1,allocation_temperature=1.)
    cls=GeometryAlignedV99Gate if aligned else CenteredV99Gate
    model=cls(base,fit,metric["variant"]=="physical",
              metric.get("scale",.1),state["target_sd"].numpy(),
              metric.get("rho_gain",.1),metric.get("pi_gain",.1))
    model.load_state_dict(state,strict=True)
    return model.double().eval()


def confirm(root:Path,output:Path,config_path:Path):
    config=json.loads(config_path.read_text())
    system_name=config["system"]
    if (config["protocol"] not in ("CENTERED_ORIGINAL_HEAT_CONFIRM_V1",
                                   "CENTERED_ORIGINAL_KURAMOTO_CONFIRM_V1",
                                   "KURAMOTO_GEOMETRY_ALIGNED_CONFIRM_V1") or
            config["status"]!="LOCKED_BEFORE_FRESH_TEST_INPUTS_AND_LABELS" or
            system_name not in ("kuramoto64","nonlinear_heat_fem") or
            not config["new_holdout_generated_after_all_checkpoints_freeze"] or
            config["test_used_for_training_or_selection"]):
        raise ValueError("original-system confirmation not locked")
    dataset_path=root/config["source_dataset"] if not Path(config["source_dataset"]).is_absolute() else Path(config["source_dataset"])
    if not dataset_path.exists():
        dataset_path=Path(config["source_dataset"]).resolve()
    bank_path=root/config["source_exact_targets"]
    with np.load(dataset_path,allow_pickle=False) as data:
        qmean,qscale,zmean,zscale=(data[k] for k in
                                   ("q_mean","q_scale","z_mean","z_scale"))
    with np.load(bank_path,allow_pickle=False) as bank:
        projector=bank["projectors"][0]
    model_root=root/config["model_root"]
    aligned=config["protocol"]=="KURAMOTO_GEOMETRY_ALIGNED_CONFIRM_V1"
    pair={}
    for seed in config["seeds"]:
        for variant in config["variants"]:
            folder=((model_root/f"epochs_{config['adapter_epochs']}"/variant/str(seed))
                    if aligned else
                    (model_root/system_name/f"scale_{config['adapter_scale']:g}"/
                     f"epochs_{config['adapter_epochs']}"/variant/str(seed)))
            metric=json.loads((folder/"metrics.json").read_text())
            target_key="targets" if aligned else "exact_bank"
            epoch_key="epochs" if aligned else None
            if (metric["sources"]["checkpoint"]!=sha(folder/"checkpoint.pt") or
                    metric["sources"]["dataset"]!=sha(dataset_path) or
                    metric["sources"][target_key]!=sha(bank_path) or
                    metric["variant"]!=variant or metric["seed"]!=seed or
                    (not aligned and metric["scale"]!=config["adapter_scale"]) or
                    (not aligned and metric["rho_gain"]!=config["rho_gain"]) or
                    (not aligned and metric["pi_gain"]!=config["pi_gain"]) or
                    (aligned and metric[epoch_key]!=config["adapter_epochs"]) or
                    metric["test_access"]):
                raise ValueError("original checkpoint provenance invalid")
            pair[(variant,seed)]=(folder,metric)
        base_key="stage1_checkpoint" if aligned else "base_checkpoint"
        if (pair[("physical",seed)][1]["sources"][base_key]!=
            pair[("physical_mean",seed)][1]["sources"][base_key] or
            pair[("physical",seed)][1]["trainable_parameter_count"]!=
            pair[("physical_mean",seed)][1]["trainable_parameter_count"]):
            raise ValueError("physical/mean base or capacity mismatch")
    rng=np.random.default_rng(config["fresh_test_seed"])
    physics=make_system(system_name)
    if system_name=="kuramoto64":
        z=rng.uniform(-.3,.3,(config["fresh_test_count"],63))
        q=np.stack([physics.parameter_from_state(zz) for zz in z])
    else:
        q=rng.uniform(-1,1,(config["fresh_test_count"],16))
        chunks=np.array_split(q,16)
        with ProcessPoolExecutor(max_workers=16) as pool:
            z=np.concatenate(list(pool.map(_solve_chunk,
                                            [(system_name,part) for part in chunks])))
    truth_residual=np.asarray([np.linalg.norm(physics.residual(zz,qq))/
                               math.sqrt(physics.state_dimension)
                               for zz,qq in zip(z,q)])
    if not np.isfinite(truth_residual).all() or truth_residual.max()>1e-8:
        raise ValueError("fresh original physical labels invalid")
    x=(q-qmean)/qscale
    y=(z-zmean)/zscale
    xt=torch.as_tensor(x,dtype=torch.float64)
    vectors={"q":q,"z":z,"x":x,"y":y,"truth_residual":truth_residual}
    rows=[]
    for seed in config["seeds"]:
        for variant in config["variants"]:
            folder,metric=pair[(variant,seed)]
            model=_load_model(folder,metric,projector,x.shape[1],y.shape[1])
            with torch.no_grad():
                natural=model(xt).numpy()
                rho_hat=model.last["rho"].clone()
                pi_hat=model.last["pi"].clone()
                predictions={"natural":natural}
                if variant=="physical":
                    means=model.target_mean.double()
                    mean_rho=torch.full_like(rho_hat,float(means[0]))
                    mean_pi=torch.as_tensor([float(means[1]),1-float(means[1])],
                                             dtype=xt.dtype).expand_as(pi_hat)
                    predictions.update({
                        "mean":model(xt,rho_override=mean_rho,pi_override=mean_pi).numpy(),
                        "rho_only":model(xt,rho_override=rho_hat,pi_override=mean_pi).numpy(),
                        "pi_only":model(xt,rho_override=mean_rho,pi_override=pi_hat).numpy(),
                        "sample_shuffled":model(xt,rho_override=rho_hat.roll(1,dims=0),
                                                 pi_override=pi_hat.roll(1,dims=0)).numpy(),
                        "sample_channel_swapped":model(xt,rho_override=rho_hat.roll(1,dims=0),
                                                        pi_override=pi_hat.roll(1,dims=0).flip(1)).numpy()})
            baseline=predictions.get("mean",natural)
            error=baseline-y
            row={"system":system_name,"variant":variant,"seed":seed,
                 "validation_mse":metric["validation_mse"],
                 "checkpoint_sha256":sha(folder/"checkpoint.pt"),
                 "interventions":{}}
            for name,pred in predictions.items():
                squared=np.mean((pred-y)**2,axis=1)
                physical=pred*zscale+zmean
                residual=np.asarray([np.linalg.norm(physics.residual(zz,qq))/
                                     math.sqrt(physics.state_dimension)
                                     for zz,qq in zip(physical,q)])
                delta=pred-baseline
                cross=2*np.sum(error*delta,axis=1)
                quadratic=np.sum(delta**2,axis=1)
                if np.max(np.abs((cross+quadratic)/y.shape[1]-
                                 (squared-np.mean(error**2,axis=1))))>1e-10:
                    raise ValueError("original-system error decomposition failed")
                row["interventions"][name]={
                    "mse":float(squared.mean()),"residual_mean":float(residual.mean()),
                    "cross_mse":float(cross.mean()/y.shape[1]),
                    "quadratic_mse":float(quadratic.mean()/y.shape[1]),
                    "beneficial_fraction":float(np.mean(squared<np.mean(error**2,axis=1)))}
                vectors[f"prediction_{variant}_{seed}_{name}"]=pred
                vectors[f"residual_{variant}_{seed}_{name}"]=residual
            rows.append(row)
            print(system_name,variant,seed,row["interventions"]["natural"]["mse"],flush=True)
    deltas=[]
    residual_deltas=[]
    for seed in config["seeds"]:
        physical=next(r for r in rows if r["variant"]=="physical" and r["seed"]==seed)
        mean=next(r for r in rows if r["variant"]=="physical_mean" and r["seed"]==seed)
        deltas.append(physical["interventions"]["natural"]["mse"]-
                      mean["interventions"]["natural"]["mse"])
        residual_deltas.append(physical["interventions"]["natural"]["residual_mean"]-
                               mean["interventions"]["natural"]["residual_mean"])
    result={"protocol":config["protocol"],"system":system_name,
            "test_count":len(q),"truth_residual_max":float(truth_residual.max()),
            "rows":rows,"mse_deltas_physical_minus_mean":deltas,
            "residual_deltas_physical_minus_mean":residual_deltas,
            "mse_seed_wins":int(np.sum(np.asarray(deltas)<0)),
            "residual_seed_wins":int(np.sum(np.asarray(residual_deltas)<0)),
            "success_rule_pass":bool(np.all(np.asarray(deltas)<0)),
            "sources":{"config":sha(config_path),"dataset":sha(dataset_path),
                       "exact_bank":sha(bank_path)}}
    output.mkdir(parents=True,exist_ok=False)
    archive=output/"vectors.npz"
    np.savez_compressed(archive,**vectors)
    result["sources"]["vectors"]=sha(archive)
    (output/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    a=p.parse_args()
    result=confirm(a.root.resolve(),a.out.resolve(),a.config.resolve())
    print(json.dumps({k:result[k] for k in
                      ("system","test_count","mse_deltas_physical_minus_mean",
                       "mse_seed_wins","residual_seed_wins","success_rule_pass")},indent=2))


if __name__=="__main__":main()
