"""Fresh original-distribution IEEE labels for matched mean-anchor adapters."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.solvers.newton import solve_regular_root
from ganar.systems import make_system
from rebuttal.centered_v99_gate_v1 import CenteredV99Gate
from rebuttal.model_v69 import CalibratedGANR


def sha(path:Path):return hashlib.sha256(path.read_bytes()).hexdigest()


def _solve_chunk(q):
    system=make_system("ieee118_acpf")
    reference=system.reference_state()
    q0=np.ones(system.parameter_dimension)
    states=[]
    for parameter in q:
        z=reference.copy()
        for fraction in np.linspace(.1,1,10):
            result=solve_regular_root(system,z,q0+fraction*(parameter-q0),max_updates=20)
            if not result.converged:
                raise ValueError("fresh IEEE continuation failed")
            z=result.state
        states.append(z)
    return np.asarray(states)


def _load(folder:Path,metrics:dict,projector:np.ndarray):
    state=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
    fit={key:state[key].numpy() for key in
         ("basis","feature_mean","feature_scale","centers","target_mean")}
    fit["dual_physical"]=state["dual"].numpy()
    fit["gamma"]=metrics["controller_gamma"]
    base=CalibratedGANR(99,180,projector,"relu",adapter_scale=.1,
                        allocation_temperature=1.0)
    model=CenteredV99Gate(base,fit,metrics["variant"]=="physical",
                          metrics["scale"],state["target_sd"].numpy())
    model.load_state_dict(state,strict=True)
    return model.double().eval()


def confirm(root:Path,output:Path,config_path:Path|None=None):
    config_path=(config_path or root/"configs/centered_ieee_original_confirm_v1.json")
    config=json.loads(config_path.read_text())
    if (config["protocol"]!="CENTERED_IEEE_ORIGINAL_CONFIRM_V1" or
            config["status"]!="LOCKED_BEFORE_FRESH_TEST_INPUTS_AND_LABELS" or
            not config["new_holdout_generated_only_after_checkpoints_freeze"] or
            config["test_used_for_training_or_selection"] or
            config["system"]!="ieee118_acpf"):
        raise ValueError("IEEE original-distribution confirmation not locked")
    dataset_path=root/config["dataset"]
    bank_path=root/config["exact_targets"]
    with np.load(dataset_path,allow_pickle=False) as data:
        qmean,qscale,zmean,zscale=(data[k] for k in
                                   ("q_mean","q_scale","z_mean","z_scale"))
        retained=data["retained_output_indices"].astype(int)
        removed=data["removed_output_indices"].astype(int)
        fixed=data["fixed_output_values"]
    with np.load(bank_path,allow_pickle=False) as bank:
        projector=bank["projectors"][0]
    model_root=root/"rebuttal_runs/CENTERED_IEEE_MEAN_ANCHOR_V1"
    models={}
    for seed in config["seeds"]:
        for variant in config["variants"]:
            folder=model_root/f"scale_{config['scale']:g}"/f"epochs_{config['adapter_epochs']}"/variant/str(seed)
            metric=json.loads((folder/"metrics.json").read_text())
            if (metric["sources"]["checkpoint"]!=sha(folder/"checkpoint.pt") or
                    metric["sources"]["dataset"]!=sha(dataset_path) or
                    metric["sources"]["exact_bank"]!=sha(bank_path) or
                    metric["variant"]!=variant or metric["seed"]!=seed or
                    metric["scale"]!=config["scale"] or
                    metric["epochs"]!=config["adapter_epochs"] or metric["test_access"]):
                raise ValueError("IEEE adapter checkpoint provenance changed")
            models[(variant,seed)]=(folder,metric)
        if (models[("physical",seed)][1]["sources"]["base_checkpoint"]!=
            models[("physical_mean",seed)][1]["sources"]["base_checkpoint"] or
            models[("physical",seed)][1]["trainable_parameter_count"]!=
            models[("physical_mean",seed)][1]["trainable_parameter_count"]):
            raise ValueError("IEEE physical/mean pair unequal base or capacity")
    rng=np.random.default_rng(config["fresh_test_seed"])
    scale=rng.uniform(*config["load_scale_range"],size=(config["fresh_test_count"],1))
    eps=rng.uniform(*config["load_heterogeneity_range"],
                    size=(config["fresh_test_count"],99))
    q=scale*(1+eps)
    chunks=np.array_split(q,16)
    with ProcessPoolExecutor(max_workers=16) as pool:
        z=np.concatenate(list(pool.map(_solve_chunk,chunks)))
    physics=make_system("ieee118_acpf")
    truth_residual=np.asarray([np.linalg.norm(physics.residual(zz,qq))/
                               math.sqrt(physics.state_dimension)
                               for zz,qq in zip(z,q)])
    if not np.isfinite(truth_residual).all() or truth_residual.max()>1e-8:
        raise ValueError("fresh IEEE states not valid physical solves")
    x=(q-qmean)/qscale
    y=(z[:,retained]-zmean)/zscale
    xt=torch.as_tensor(x,dtype=torch.float64)
    vectors={"q":q,"z":z,"x":x,"y":y,"truth_residual":truth_residual}
    rows=[]
    for seed in config["seeds"]:
        for variant in config["variants"]:
            folder,metrics=models[(variant,seed)]
            model=_load(folder,metrics,projector)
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
            row={"variant":variant,"seed":seed,
                 "validation_mse":metrics["validation_mse"],
                 "checkpoint_sha256":sha(folder/"checkpoint.pt"),
                 "interventions":{}}
            for name,pred in predictions.items():
                squared=np.mean((pred-y)**2,axis=1)
                reduced=pred*zscale+zmean
                physical=np.empty_like(z)
                physical[:,retained]=reduced
                physical[:,removed]=fixed
                residual=np.asarray([np.linalg.norm(physics.residual(zz,qq))/
                                     math.sqrt(physics.state_dimension)
                                     for zz,qq in zip(physical,q)])
                delta=pred-baseline
                cross=2*np.sum(error*delta,axis=1)
                quadratic=np.sum(delta**2,axis=1)
                if np.max(np.abs((cross+quadratic)/y.shape[1]-
                                 (squared-np.mean(error**2,axis=1))))>1e-10:
                    raise ValueError("IEEE error decomposition failed")
                row["interventions"][name]={
                    "mse":float(squared.mean()),"residual_mean":float(residual.mean()),
                    "cross_mse":float(cross.mean()/y.shape[1]),
                    "quadratic_mse":float(quadratic.mean()/y.shape[1]),
                    "beneficial_fraction":float(np.mean(squared<np.mean(error**2,axis=1)))}
                vectors[f"prediction_{variant}_{seed}_{name}"]=pred
                vectors[f"residual_{variant}_{seed}_{name}"]=residual
            rows.append(row)
            print(variant,seed,row["interventions"]["natural"]["mse"],flush=True)
    deltas=[]
    residual_deltas=[]
    for seed in config["seeds"]:
        a=next(row for row in rows if row["variant"]=="physical" and row["seed"]==seed)
        b=next(row for row in rows if row["variant"]=="physical_mean" and row["seed"]==seed)
        deltas.append(a["interventions"]["natural"]["mse"]-
                      b["interventions"]["natural"]["mse"])
        residual_deltas.append(a["interventions"]["natural"]["residual_mean"]-
                               b["interventions"]["natural"]["residual_mean"])
    result={"protocol":config["protocol"],"test_count":len(q),
            "truth_residual_max":float(truth_residual.max()),
            "rows":rows,"mse_deltas_physical_minus_mean":deltas,
            "residual_deltas_physical_minus_mean":residual_deltas,
            "mse_seed_wins":int(np.sum(np.asarray(deltas)<0)),
            "residual_seed_wins":int(np.sum(np.asarray(residual_deltas)<0)),
            "success_rule_pass":bool(np.all(np.asarray(deltas)<0)),
            "sources":{"config":sha(config_path),"dataset":sha(dataset_path),
                       "exact_bank":sha(bank_path)}}
    output.mkdir(parents=True,exist_ok=False)
    path=output/"vectors.npz"
    np.savez_compressed(path,**vectors)
    result["sources"]["vectors"]=sha(path)
    (output/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,default=None)
    a=p.parse_args()
    result=confirm(a.root.resolve(),a.out.resolve(),
                   a.config.resolve() if a.config else None)
    print(json.dumps({k:result[k] for k in
                      ("test_count","mse_deltas_physical_minus_mean",
                       "mse_seed_wins","residual_seed_wins","success_rule_pass")},indent=2))


if __name__=="__main__":main()
