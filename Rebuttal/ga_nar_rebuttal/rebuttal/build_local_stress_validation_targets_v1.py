"""Exact physical rho/pi on held-out validation inputs of stress sweeps."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_orthonormal_response_targets_v96 import allocation
from rebuttal.run_abok_v19_ieee_independent_gate import response_bank as ieee_response_bank
from rebuttal.run_lrkz_other_systems_gate_v50 import response_bank as other_response_bank


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path, output: Path, system: str) -> dict:
    config_path = root / "configs/local_physical_stress_strata_v1.json"
    config = json.loads(config_path.read_text())
    if (config["protocol"] != "LOCAL_PHYSICAL_STRESS_STRATA_V1" or
            config["status"] != "VALIDATION_STRATA_DEFINED_BEFORE_STRATIFIED_RESULTS" or
            system not in config["systems"] or not config["no_test_inputs_or_labels"]):
        raise ValueError("stress validation target protocol mismatch")
    dataset_path = root / "rebuttal_runs/LOCAL_PHYSICAL_STRESS_V1" / system / "dataset.npz"
    target_path = root / "rebuttal_runs/LOCAL_PHYSICAL_STRESS_TARGETS_V1" / system / "full_512/targets.npz"
    with np.load(dataset_path,allow_pickle=False) as data:
        q=data["qval"]
        states=data["zval_full"]
        qscale,zscale=data["q_scale"],data["z_scale"]
        retained=(data["retained_output_indices"].astype(int)
                  if system=="ieee118_acpf" else None)
        x=(q-data["q_mean"])/qscale
        y=(data["zval"]-data["z_mean"])/zscale
    with np.load(target_path,allow_pickle=False) as target:
        projector=target["projector"]
        normalizer=float(target["normalizer"])
    bank_path=root/"rebuttal_runs/LRKZ_EXACT_TRACE_TARGETS_V97"/system/"targets.npz"
    with np.load(bank_path,allow_pickle=False) as bank:
        basis=bank["orthonormal_bases"][0]
    d=q.shape[1]
    rank=int(round(np.trace(projector)))
    hutch=np.broadcast_to(np.sqrt(d)*np.eye(d),(len(q),d,d))
    scores=np.empty((2,len(q),d))
    for i in (0,1):
        directions=np.broadcast_to(basis[i].T,(len(q),d,d))
        if system=="ieee118_acpf":
            raw,valid,_=ieee_response_bank(q,states,qscale,zscale,retained,
                                            directions,hutch,.02,16,4)
        else:
            raw,valid,_=other_response_bank(system,q,states,qscale,zscale,
                                             directions,hutch,.02,16,4)
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError("stress validation response incomplete")
        scores[i]=raw.mean(axis=-1)
    totals=scores.sum(axis=-1)
    rho=totals.mean(axis=0)/(totals.mean(axis=0)+normalizer)
    fractions=np.stack([allocation(scores[i],rank)[0] for i in (0,1)])
    pi0=fractions.mean(axis=0)
    pi=np.stack((pi0,1-pi0),axis=-1)
    folder=output/system
    folder.mkdir(parents=True,exist_ok=False)
    path=folder/"targets.npz"
    np.savez_compressed(path,q=q,x=x,y=y,rho=rho,pi=pi,scores=scores)
    report={"protocol":config["protocol"],"system":system,"count":len(q),
            "rho_sd":float(rho.std()),"pi_sd":float(pi0.std()),
            "rho_basis_split_rmse":float(np.mean((totals[0]/(totals[0]+normalizer)-
                                                totals[1]/(totals[1]+normalizer))**2)**.5),
            "pi_basis_split_rmse":float(np.mean((fractions[0]-fractions[1])**2)**.5),
            "sources":{"config":sha(config_path),"dataset":sha(dataset_path),
                       "train_targets":sha(target_path),"basis":sha(bank_path),
                       "validation_targets":sha(path),"builder":sha(Path(__file__))}}
    (folder/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--system",required=True)
    a=p.parse_args()
    print(json.dumps(build(a.root.resolve(),a.out.resolve(),a.system),indent=2))


if __name__=="__main__":main()
