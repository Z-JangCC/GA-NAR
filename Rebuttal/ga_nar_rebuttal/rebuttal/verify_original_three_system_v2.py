"""Verify paired checkpoints, exact targets, and samplewise test identities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


PAIRS={
    "ieee118_acpf":("CENTERED_IEEE_MEAN_ANCHOR_V1/scale_0.1/epochs_100",
                     "CENTERED_IEEE_ORIGINAL_CONFIRM_V1",
                     "CENTERED_IEEE_ORIGINAL_EXTERNAL_V1",3072),
    "kuramoto64":("KURAMOTO_GEOMETRY_ALIGNED_V1/epochs_100",
                   "KURAMOTO_GEOMETRY_ALIGNED_CONFIRM_V1",
                   "KURAMOTO_GEOMETRY_ALIGNED_EXTERNAL_V1",1032),
    "nonlinear_heat_fem":("CENTERED_MEAN_ORIGINAL_V2/nonlinear_heat_fem/scale_0.1/epochs_100",
                          "CENTERED_HEAT_ORIGINAL_CONFIRM_V1",
                          "CENTERED_HEAT_ORIGINAL_EXTERNAL_V1",3072),
}


def sha(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root:Path)->dict:
    run_root=root/"rebuttal_runs"
    records=[]
    for system,(pair_root,first_name,second_name,count) in PAIRS.items():
        target_summary_path=(run_root/"LOCAL_ORACLE_VALIDATION_V1"/system/"summary.json")
        target_summary=json.loads(target_summary_path.read_text())
        target_path=target_summary_path.with_name("targets.npz")
        if (target_summary["sources"]["targets"]!=sha(target_path) or
                target_summary["source_state_residual_max"]>1e-8 or
                target_summary["rho_basis_split_rmse"]>
                .05*target_summary["rho_sd"] or
                target_summary["pi_basis_split_rmse"]>
                .05*target_summary["pi_dominant_sd"]):
            raise ValueError(f"exact validation target gate failed: {system}")
        for seed in (0,1,2):
            paths=[run_root/pair_root/variant/str(seed)
                   for variant in ("physical","physical_mean")]
            metrics=[json.loads((path/"metrics.json").read_text()) for path in paths]
            states=[torch.load(path/"checkpoint.pt",map_location="cpu",weights_only=True)
                    for path in paths]
            source_key="stage1_checkpoint" if system=="kuramoto64" else "base_checkpoint"
            if (metrics[0]["sources"][source_key]!=metrics[1]["sources"][source_key] or
                    any(metric["trainable_parameter_count"]!=count for metric in metrics) or
                    any(metric["sources"]["checkpoint"]!=sha(path/"checkpoint.pt")
                        for path,metric in zip(paths,metrics))):
                raise ValueError(f"matched pair source/capacity invalid: {system}/{seed}")
            fixed_keys=[key for key in states[0] if key.startswith("base.")]
            fixed_keys += [key for key in ("basis","feature_mean","feature_scale",
                                          "centers","target_mean","target_sd")
                           if key in states[0]]
            if not all(torch.equal(states[0][key],states[1][key]) for key in fixed_keys):
                raise ValueError(f"frozen mean base/kernel changed across arms: {system}/{seed}")
            if torch.equal(states[0]["dual"],states[1]["dual"]) or not torch.all(states[1]["dual"]==0):
                raise ValueError(f"physical and mean target mapping not isolated: {system}/{seed}")
        q_hashes=[]
        for name in (first_name,second_name):
            folder=run_root/name
            result=json.loads((folder/"results.json").read_text())
            archive=folder/"vectors.npz"
            if (result["sources"]["vectors"]!=sha(archive) or
                    result["mse_seed_wins"]!=3 or not result["success_rule_pass"] or
                    result["test_count"] not in (1000,2000)):
                raise ValueError(f"test confirmation invalid: {folder}")
            with np.load(archive,allow_pickle=False) as vectors:
                y=vectors["y"]
                q_hashes.append(hashlib.sha256(np.ascontiguousarray(
                    vectors["q"]).view(np.uint8)).hexdigest())
                for seed in (0,1,2):
                    p=vectors[f"prediction_physical_{seed}_natural"]
                    m=vectors[f"prediction_physical_{seed}_mean"]
                    e=m-y
                    delta=p-m
                    cross=2*np.sum(e*delta,axis=1)/y.shape[1]
                    quadratic=np.sum(delta**2,axis=1)/y.shape[1]
                    changed=np.mean((p-y)**2,axis=1)-np.mean(e**2,axis=1)
                    if np.max(np.abs(cross+quadratic-changed))>1e-10:
                        raise ValueError(f"error identity failed: {system}/{name}/{seed}")
                    row=next(row for row in result["rows"] if row["variant"]=="physical" and row["seed"]==seed)
                    if (abs(row["interventions"]["natural"]["cross_mse"]-cross.mean())>1e-10 or
                            abs(row["interventions"]["natural"]["quadratic_mse"]-quadratic.mean())>1e-10):
                        raise ValueError("saved decomposition does not replay")
            records.append({"system":system,"bank":name,"count":result["test_count"],
                            "mse_wins":result["mse_seed_wins"],
                            "residual_wins":result["residual_seed_wins"],
                            "vectors_sha256":sha(archive)})
        if q_hashes[0]==q_hashes[1]:
            raise ValueError(f"independent test banks identical: {system}")
    return {"status":"PASS_ORIGINAL_THREE_SYSTEM_LOCAL_PHYSICS_V2",
            "systems":len(PAIRS),"test_banks":len(records),
            "paired_checkpoints":len(PAIRS)*3*2,
            "records":records}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=verify(a.root.resolve())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(result["status"])


if __name__=="__main__":main()
