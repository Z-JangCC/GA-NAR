"""One-shot fresh Heat FEM high-response confirmation after locked validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.build_lrkz_orthonormal_response_targets_v96 import allocation
from rebuttal.evaluate_kernel_stress_strata_v1 import _prediction
from rebuttal.prepare_local_physical_stress_v1 import _sample, _states
from rebuttal.run_lrkz_other_systems_gate_v50 import response_bank


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confirm(root: Path, output: Path) -> dict:
    config_path=root/"configs/local_stress_heat_highrho_confirm_v1.json"
    config=json.loads(config_path.read_text())
    if (config["protocol"]!="LOCAL_STRESS_HEAT_HIGH_RHO_CONFIRM_V1" or
            config["status"]!="LOCKED_BEFORE_FRESH_TEST_INPUTS_AND_LABELS" or
            not config["no_test_access_for_selection"] or
            config["system"]!="nonlinear_heat_fem"):
        raise ValueError("heat stress confirmation not locked")
    system_name=config["system"]
    source_path=root/"rebuttal_runs/LOCAL_PHYSICAL_STRESS_V1"/system_name/"dataset.npz"
    target_path=root/config["geometry_target_root"]/system_name/"full_512/targets.npz"
    source_config=json.loads((root/"configs/local_physical_stress_v1.json").read_text())[system_name]
    with np.load(source_path,allow_pickle=False) as source:
        qmean,qscale,zmean,zscale=(source[key] for key in
                                   ("q_mean","q_scale","z_mean","z_scale"))
    with np.load(target_path,allow_pickle=False) as target:
        projector=target["projector"]
        normalizer=float(target["normalizer"])
        train_rho=target["rho"]
        train_pi=target["pi"]
    if abs(float(np.quantile(train_rho,.75))-config["primary_threshold"])>1e-12:
        raise ValueError("locked physical response threshold changed")
    model_root=root/config["model_root"]
    checkpoint_rows={}
    for variant in config["variants"]:
        for seed in config["seeds"]:
            folder=(model_root/"runs"/system_name/f"scale_{config['scale']:g}"/
                    f"gain_{config['rho_gain']:g}_{config['pi_gain']:g}"/variant/str(seed))
            metric=json.loads((folder/"metrics.json").read_text())
            if (metric["sources"]["checkpoint"]!=sha(folder/"checkpoint.pt") or
                    metric["sources"]["dataset"]!=sha(source_path) or
                    metric["sources"]["targets"]!=sha(target_path) or
                    metric["variant"]!=variant or metric["seed"]!=seed):
                raise ValueError("frozen Heat checkpoint source changed")
            checkpoint_rows[(variant,seed)]=(folder,metric)
    for seed in config["seeds"]:
        a=checkpoint_rows[("physical",seed)][1]
        b=checkpoint_rows[("physical_mean",seed)][1]
        if a["sources"]["anchor"]!=b["sources"]["anchor"] or a["active_parameter_count"]!=b["active_parameter_count"]:
            raise ValueError("Heat matched anchor/capacity broken")
    q=_sample(system_name,config["fresh_test_count"],config["fresh_test_seed"],source_config)
    z=_states(system_name,q,config["fresh_test_seed"],source_config)
    physics=make_system(system_name)
    truth_residual=np.asarray([np.linalg.norm(physics.residual(zz,qq))/
                               math.sqrt(physics.state_dimension)
                               for zz,qq in zip(z,q)])
    if truth_residual.max()>1e-8:
        raise ValueError("fresh Heat solver labels invalid")
    bank_path=root/"rebuttal_runs/LRKZ_EXACT_TRACE_TARGETS_V97"/system_name/"targets.npz"
    with np.load(bank_path,allow_pickle=False) as bank:
        basis=bank["orthonormal_bases"][0]
    d=q.shape[1]
    hutch=np.broadcast_to(np.sqrt(d)*np.eye(d),(len(q),d,d))
    scores=np.empty((2,len(q),d))
    for i in (0,1):
        directions=np.broadcast_to(basis[i].T,(len(q),d,d))
        raw,valid,_=response_bank(system_name,q,z,qscale,zscale,directions,hutch,.02,16,4)
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError("fresh Heat exact trace incomplete")
        scores[i]=raw.mean(axis=-1)
    total=scores.sum(axis=-1).mean(axis=0)
    rho=total/(total+normalizer)
    rank=int(round(np.trace(projector)))
    pi0=np.mean([allocation(scores[i],rank)[0] for i in (0,1)],axis=0)
    pi=np.stack((pi0,1-pi0),axis=-1)
    mask=rho>=config["primary_threshold"]
    if mask.sum()<config["minimum_primary_count"]:
        raise ValueError("fresh Heat primary stratum too small")
    x=(q-qmean)/qscale
    y=(z-zmean)/zscale
    vectors={"q":q,"z":z,"rho":rho,"pi":pi,"primary_mask":mask,
             "target_std":y}
    rows=[]
    for variant in config["variants"]:
        for seed in config["seeds"]:
            folder,metric=checkpoint_rows[(variant,seed)]
            pred=_prediction(folder,metric,x,y.shape[1])
            squared=np.mean((pred-y)**2,axis=1)
            physical=pred*zscale+zmean
            residual=np.asarray([np.linalg.norm(physics.residual(zz,qq))/
                                 math.sqrt(physics.state_dimension)
                                 for zz,qq in zip(physical,q)])
            vectors[f"prediction_{variant}_{seed}"]=pred
            vectors[f"residual_{variant}_{seed}"]=residual
            rows.append({"variant":variant,"seed":seed,
                         "primary_mse":float(squared[mask].mean()),
                         "full_mse":float(squared.mean()),
                         "primary_residual_mean":float(residual[mask].mean()),
                         "full_residual_mean":float(residual.mean()),
                         "validation_mse":metric["validation_mse"],
                         "checkpoint_sha256":sha(folder/"checkpoint.pt")})
    physical={row["seed"]:row for row in rows if row["variant"]=="physical"}
    mean={row["seed"]:row for row in rows if row["variant"]=="physical_mean"}
    deltas=[physical[s]["primary_mse"]-mean[s]["primary_mse"] for s in config["seeds"]]
    result={"protocol":config["protocol"],"fresh_test_count":len(q),
            "primary_count":int(mask.sum()),"truth_residual_max":float(truth_residual.max()),
            "rows":rows,"primary_mse_deltas_physical_minus_mean":deltas,
            "primary_mse_seed_wins":int(np.sum(np.asarray(deltas)<0)),
            "success_rule_pass":bool(np.all(np.asarray(deltas)<0)),
            "sources":{"config":sha(config_path),"dataset":sha(source_path),
                       "train_targets":sha(target_path),"exact_basis_bank":sha(bank_path)}}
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
    a=p.parse_args()
    result=confirm(a.root.resolve(),a.out.resolve())
    print(json.dumps({key:result[key] for key in
                      ("fresh_test_count","primary_count","primary_mse_deltas_physical_minus_mean",
                       "primary_mse_seed_wins","success_rule_pass")},indent=2))


if __name__=="__main__":main()
