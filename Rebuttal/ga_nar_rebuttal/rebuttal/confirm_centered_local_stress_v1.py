"""Fresh matched test and same-weight interventions for centered local gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.baselines import MatchedActivation
from rebuttal.centered_physical_gate_v1 import CenteredPhysicalGate
from rebuttal.prepare_local_physical_stress_v1 import _sample, _states


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_model(folder: Path, metrics: dict, dimension: int, output_dim: int):
    state=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
    fit={key:state[key].numpy() for key in
         ("basis","feature_mean","feature_scale","centers","target_mean")}
    fit["dual_physical"]=state["dual"].numpy()
    fit["gamma"]=metrics["controller_gamma"]
    fit["absolute"]=metrics["system"]=="kuramoto64"
    anchor=MatchedActivation(dimension,output_dim,metrics["activation"])
    model=CenteredPhysicalGate(anchor,fit,metrics["variant"]=="physical",
                               metrics["scale"],metrics["rho_gain"],
                               metrics["pi_gain"],state["target_sd"].numpy())
    model.load_state_dict(state,strict=True)
    return model.double().eval()


def confirm(root: Path, output: Path, system_name: str,
            config_path: Path | None = None) -> dict:
    config_path=(config_path or root/"configs/centered_local_stress_confirm_v1.json")
    config=json.loads(config_path.read_text())
    spec=config["systems"].get(system_name)
    if (config["protocol"] not in ("CENTERED_LOCAL_STRESS_CONFIRM_V1",
                                   "CENTERED_LOCAL_IEEE_CONFIRM_V1") or
            config["status"]!="LOCKED_BEFORE_FRESH_TEST_INPUTS_AND_LABELS" or
            spec is None or not config["new_test_generated_after_all_six_checkpoints"] or
            config["test_used_for_training_or_selection"]):
        raise ValueError("centered confirmation not locked")
    dataset_path=root/"rebuttal_runs/LOCAL_PHYSICAL_STRESS_V1"/system_name/"dataset.npz"
    target_path=root/"rebuttal_runs/LOCAL_PHYSICAL_STRESS_TARGETS_V1"/system_name/"full_512/targets.npz"
    stress_config=json.loads((root/"configs/local_physical_stress_v1.json").read_text())[system_name]
    with np.load(dataset_path,allow_pickle=False) as data:
        qmean,qscale,zmean,zscale=(data[k] for k in
                                   ("q_mean","q_scale","z_mean","z_scale"))
    checkpoint_root=root/"rebuttal_runs/CENTERED_LOCAL_STRESS_VALIDATION_V1"
    pair={}
    for seed in config["seeds"]:
        for variant in config["variants"]:
            folder=checkpoint_root/system_name/f"scale_{spec['scale']:g}"/variant/str(seed)
            metric=json.loads((folder/"metrics.json").read_text())
            if (metric["sources"]["checkpoint"]!=sha(folder/"checkpoint.pt") or
                    metric["sources"]["dataset"]!=sha(dataset_path) or
                    metric["sources"]["targets"]!=sha(target_path) or
                    metric["variant"]!=variant or metric["seed"]!=seed or
                    metric["scale"]!=spec["scale"] or
                    metric["rho_gain"]!=spec["rho_gain"] or
                    metric["pi_gain"]!=spec["pi_gain"] or metric["test_access"]):
                raise ValueError("centered checkpoint source mismatch")
            pair[(variant,seed)]=(folder,metric)
        physical=pair[("physical",seed)][1]
        mean=pair[("physical_mean",seed)][1]
        if (physical["sources"]["anchor"]!=mean["sources"]["anchor"] or
                physical["active_parameter_count"]!=mean["active_parameter_count"]):
            raise ValueError("centered pair anchor/capacity mismatch")
    physics=make_system(system_name)
    q=_sample(system_name,config["fresh_test_count"],spec["fresh_test_seed"],stress_config)
    z=_states(system_name,q,spec["fresh_test_seed"],stress_config)
    truth_residual=np.asarray([np.linalg.norm(physics.residual(zz,qq)) /
                               math.sqrt(physics.state_dimension)
                               for zz,qq in zip(z,q)])
    if not np.isfinite(truth_residual).all() or truth_residual.max()>1e-8:
        raise ValueError("fresh physical stress labels invalid")
    retained = None
    removed = None
    fixed = None
    if system_name=="ieee118_acpf":
        source=root/"data_store/processed/ieee118_acpf_v2/dataset.npz"
        with np.load(source,allow_pickle=False) as metadata:
            retained=metadata["retained_output_indices"].astype(int)
            removed=metadata["removed_output_indices"].astype(int)
            fixed=metadata["fixed_output_values"]
        if not np.array_equal(retained,np.load(dataset_path)["retained_output_indices"]):
            raise ValueError("IEEE reduced-output map changed")
    x=(q-qmean)/qscale
    y=((z[:,retained] if retained is not None else z)-zmean)/zscale
    xt=torch.as_tensor(x,dtype=torch.float64)
    vectors={"q":q,"z":z,"x":x,"y":y,"truth_residual":truth_residual}
    rows=[]
    for seed in config["seeds"]:
        for variant in config["variants"]:
            folder,metric=pair[(variant,seed)]
            model=_load_model(folder,metric,x.shape[1],y.shape[1])
            with torch.no_grad():
                natural=model(xt).numpy()
                rho_hat=model.last["rho"].clone()
                pi_hat=model.last["pi"].clone()
                predictions={"natural":natural}
                if variant=="physical":
                    mean_rho=torch.full_like(rho_hat,float(model.target_mean[0]))
                    mean_pi0=float(model.target_mean[1])
                    mean_pi=torch.as_tensor([mean_pi0,1-mean_pi0],dtype=xt.dtype).expand_as(pi_hat)
                    predictions.update({
                        "mean":model(xt,rho_override=mean_rho,pi_override=mean_pi).numpy(),
                        "rho_only":model(xt,rho_override=rho_hat,pi_override=mean_pi).numpy(),
                        "pi_only":model(xt,rho_override=mean_rho,pi_override=pi_hat).numpy(),
                        "sample_shuffled":model(xt,rho_override=rho_hat.roll(1,dims=0),
                                                 pi_override=pi_hat.roll(1,dims=0)).numpy(),
                        "sample_channel_swapped":model(xt,rho_override=rho_hat.roll(1,dims=0),
                                                        pi_override=pi_hat.roll(1,dims=0).flip(1)).numpy()})
            entry={"system":system_name,"variant":variant,"seed":seed,
                   "validation_mse":metric["validation_mse"],
                   "checkpoint_sha256":sha(folder/"checkpoint.pt"),"interventions":{}}
            baseline=predictions.get("mean",natural)
            error=baseline-y
            for name,pred in predictions.items():
                squared=np.mean((pred-y)**2,axis=1)
                physical_state=pred*zscale+zmean
                if retained is not None:
                    complete=np.empty((len(q),len(retained)+len(removed)))
                    complete[:,retained]=physical_state
                    complete[:,removed]=fixed
                    physical_state=complete
                residual=np.asarray([np.linalg.norm(physics.residual(zz,qq)) /
                                     math.sqrt(physics.state_dimension)
                                     for zz,qq in zip(physical_state,q)])
                delta=pred-baseline
                cross=2*np.sum(error*delta,axis=1)
                quadratic=np.sum(delta**2,axis=1)
                if np.max(np.abs((cross+quadratic)/y.shape[1]-
                                 (squared-np.mean(error**2,axis=1))))>1e-10:
                    raise ValueError("centered test error decomposition failed")
                entry["interventions"][name]={
                    "mse":float(squared.mean()),"residual_mean":float(residual.mean()),
                    "cross_mse":float(cross.mean()/y.shape[1]),
                    "quadratic_mse":float(quadratic.mean()/y.shape[1]),
                    "beneficial_fraction":float(np.mean(squared<np.mean(error**2,axis=1)))}
                vectors[f"prediction_{variant}_{seed}_{name}"]=pred
                vectors[f"residual_{variant}_{seed}_{name}"]=residual
            rows.append(entry)
            print(system_name,variant,seed,entry["interventions"]["natural"]["mse"],flush=True)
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
                       "targets":sha(target_path)}}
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
    p.add_argument("--system",required=True)
    p.add_argument("--config",type=Path,default=None)
    a=p.parse_args()
    result=confirm(a.root.resolve(),a.out.resolve(),a.system,
                   a.config.resolve() if a.config else None)
    print(json.dumps({k:result[k] for k in
                      ("system","test_count","mse_deltas_physical_minus_mean",
                       "mse_seed_wins","residual_seed_wins","success_rule_pass")},indent=2))


if __name__=="__main__":main()
