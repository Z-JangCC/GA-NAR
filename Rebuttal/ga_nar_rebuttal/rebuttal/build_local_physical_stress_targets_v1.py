"""Build V97-definition exact local targets on physical stress geometry."""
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


def build(root: Path, out: Path, system: str, count: int) -> dict:
    config_path = root / "configs/local_physical_stress_v1.json"
    config = json.loads(config_path.read_text())
    if (config["protocol"] != "LOCAL_PHYSICAL_STRESS_V1" or
            config["status"] != "TRAIN_VALIDATION_GEOMETRY_ONLY_BEFORE_TEST" or
            system not in config["systems"] or
            count not in (config["target_pilot_centers"],config["target_full_centers"])):
        raise ValueError("stress target protocol mismatch")
    source_path = root / "rebuttal_runs/LOCAL_PHYSICAL_STRESS_V1" / system / "dataset.npz"
    source_manifest = json.loads(source_path.with_name("manifest.json").read_text())
    if source_manifest["sources"]["dataset"] != sha(source_path):
        raise ValueError("stress dataset provenance mismatch")
    bank_path = root / "rebuttal_runs/LRKZ_EXACT_TRACE_TARGETS_V97" / system / "targets.npz"
    with np.load(source_path,allow_pickle=False) as source:
        q=source["qgeo"][:count]
        states=source["zgeo_full"][:count]
        qscale=source["q_scale"]
        zscale=source["z_scale"]
        retained=(source["retained_output_indices"].astype(int)
                  if system=="ieee118_acpf" else None)
    with np.load(bank_path,allow_pickle=False) as bank:
        basis=bank["orthonormal_bases"][0]
        projector=bank["projectors"][0]
    d=q.shape[1]
    rank=int(round(np.trace(projector)))
    exact_hutch=np.broadcast_to(np.sqrt(d)*np.eye(d),(len(q),d,d))
    scores=np.empty((2,len(q),d))
    for i in (0,1):
        directions=np.broadcast_to(basis[i].T,(len(q),d,d))
        if system=="ieee118_acpf":
            raw,valid,_=ieee_response_bank(q,states,qscale,zscale,retained,
                                            directions,exact_hutch,.02,16,4)
        else:
            raw,valid,_=other_response_bank(system,q,states,qscale,zscale,
                                             directions,exact_hutch,.02,16,4)
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError(f"invalid exact stress response: {system} basis {i}")
        scores[i]=raw.mean(axis=-1)
    basis_total=scores.sum(axis=-1)
    total=basis_total.mean(axis=0)
    normalizer=float(total.mean())
    rho=total/(total+normalizer)
    pi_basis=np.stack([allocation(scores[i],rank)[0] for i in (0,1)])
    pi0=pi_basis.mean(axis=0)
    pi=np.stack((pi0,1-pi0),axis=-1)
    rho_basis=basis_total/(basis_total+normalizer)
    rho_split=float(np.mean((rho_basis[0]-rho_basis[1])**2)**.5)
    pi_split=float(np.mean((pi_basis[0]-pi_basis[1])**2)**.5)
    folder=out/system/(f"pilot_{count}" if count==64 else f"full_{count}")
    folder.mkdir(parents=True,exist_ok=False)
    path=folder/"targets.npz"
    np.savez_compressed(path,q=q,states=states,rho=rho,pi=pi,
                        scores=scores,projector=projector,normalizer=normalizer)
    result={"protocol":config["protocol"],"system":system,"count":len(q),
            "rho_mean":float(rho.mean()),"rho_sd":float(rho.std()),
            "pi_dominant_mean":float(pi0.mean()),"pi_dominant_sd":float(pi0.std()),
            "rho_basis_split_rmse":rho_split,"pi_basis_split_rmse":pi_split,
            "rho_split_over_sd":rho_split/max(float(rho.std()),1e-12),
            "pi_split_over_sd":pi_split/max(float(pi0.std()),1e-12),
            "sources":{"config":sha(config_path),"dataset":sha(source_path),
                       "source_exact_bank":sha(bank_path),"targets":sha(path),
                       "builder":sha(Path(__file__))}}
    (folder/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--system",required=True)
    p.add_argument("--count",type=int,required=True)
    a=p.parse_args()
    print(json.dumps(build(a.root.resolve(),a.out.resolve(),a.system,a.count),indent=2))


if __name__=="__main__":main()
