"""Same-entry mean/predicted/exact-rho-pi interventions on frozen centered gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.centered_v99_gate_v1 import CenteredV99Gate
from rebuttal.geometry_aligned_v99_gate_v1 import GeometryAlignedV99Gate
from rebuttal.model_v69 import CalibratedGANR


def sha(path:Path):return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoint(root:Path,system:str,seed:int,model_kind:str):
    if system=="ieee118_acpf":
        folder=(root/"rebuttal_runs/CENTERED_IEEE_MEAN_ANCHOR_V1"/
                "scale_0.1/epochs_100/physical"/str(seed))
    elif system=="kuramoto64" and model_kind=="geometry_aligned":
        folder=(root/"rebuttal_runs/KURAMOTO_GEOMETRY_ALIGNED_V1"/
                "epochs_100/physical"/str(seed))
    else:
        folder=(root/"rebuttal_runs/CENTERED_MEAN_ORIGINAL_V2"/system/
                "scale_0.1/epochs_100/physical"/str(seed))
    metrics=json.loads((folder/"metrics.json").read_text())
    state=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
    if metrics["sources"]["checkpoint"]!=sha(folder/"checkpoint.pt"):
        raise ValueError("centered oracle source checkpoint changed")
    return metrics,state,folder


def evaluate(root:Path,output:Path,system:str,seed:int,model_kind:str="standard"):
    oracle_path=(root/"rebuttal_runs/LOCAL_ORACLE_VALIDATION_V1"/system/"targets.npz")
    summary=json.loads(oracle_path.with_name("summary.json").read_text())
    if summary["sources"]["targets"]!=sha(oracle_path):
        raise ValueError("exact validation oracle target changed")
    with np.load(oracle_path,allow_pickle=False) as bank:
        q,x,y,rt,pt=(bank[k] for k in ("q","x","y","rho","pi"))
    source_bank_path=root/"rebuttal_runs/LRKZ_EXACT_TRACE_TARGETS_V97"/system/"targets.npz"
    with np.load(source_bank_path,allow_pickle=False) as bank:
        projector=bank["projectors"][0]
    metrics,state,folder=_checkpoint(root,system,seed,model_kind)
    activation=metrics.get("activation","relu" if system=="ieee118_acpf" or
                           model_kind=="geometry_aligned" else None)
    if activation is None:
        raise ValueError("checkpoint activation unavailable")
    fit={key:state[key].numpy() for key in
         ("basis","feature_mean","feature_scale","centers","target_mean")}
    fit.update({"dual_physical":state["dual"].numpy(),
                "gamma":metrics["controller_gamma"],
                "absolute":system=="kuramoto64"})
    base=CalibratedGANR(x.shape[1],y.shape[1],projector,activation,
                        adapter_scale=.1,allocation_temperature=1.)
    cls=(GeometryAlignedV99Gate if model_kind=="geometry_aligned"
         else CenteredV99Gate)
    model=cls(base,fit,True,metrics.get("scale",.1),
              state["target_sd"].numpy(),
              metrics.get("rho_gain",.1 if model_kind=="geometry_aligned" else 1.),
              metrics.get("pi_gain",.1 if model_kind=="geometry_aligned" else 1.))
    model.load_state_dict(state,strict=True)
    model=model.double().eval()
    xt=torch.as_tensor(x,dtype=torch.float64)
    oracle_rho=torch.as_tensor(rt,dtype=torch.float64)
    oracle_pi=torch.as_tensor(pt,dtype=torch.float64)
    means=model.target_mean.double()
    mean_rho=torch.full_like(oracle_rho,float(means[0]))
    mean_pi=torch.as_tensor([float(means[1]),1-float(means[1])],
                             dtype=torch.float64).expand_as(oracle_pi)
    with torch.no_grad():
        pred=model(xt)
        predicted_rho,predicted_pi=model.last["rho"].clone(),model.last["pi"].clone()
        controls={
            "mean":(mean_rho,mean_pi),
            "predicted":(predicted_rho,predicted_pi),
            "oracle":(oracle_rho,oracle_pi),
            "oracle_rho_mean_pi":(oracle_rho,mean_pi),
            "mean_rho_oracle_pi":(mean_rho,oracle_pi),
            "oracle_rho_predicted_pi":(oracle_rho,predicted_pi),
            "predicted_rho_oracle_pi":(predicted_rho,oracle_pi),
        }
        predictions={name:model(xt,rho_override=rho,pi_override=pi).numpy()
                     for name,(rho,pi) in controls.items()}
    if not np.allclose(pred.numpy(),predictions["predicted"],atol=1e-10,rtol=0):
        raise ValueError("predicted descriptor replay changed output")
    source_dataset=(root/"data_store/processed/ieee118_acpf_v2/dataset.npz"
                    if system=="ieee118_acpf" else
                    Path("GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed")/system/"dataset.npz")
    with np.load(source_dataset,allow_pickle=False) as data:
        zmean,zscale=data["z_mean"],data["z_scale"]
        retained=(data["retained_output_indices"].astype(int)
                  if system=="ieee118_acpf" else None)
        removed=(data["removed_output_indices"].astype(int)
                 if system=="ieee118_acpf" else None)
        fixed=(data["fixed_output_values"] if system=="ieee118_acpf" else None)
    physics=make_system(system)
    baseline=predictions["mean"]
    e=baseline-y
    records={}
    vectors={"q":q,"x":x,"y":y,"rho_oracle":rt,"pi_oracle":pt,
             "rho_predicted":predicted_rho.numpy(),
             "pi_predicted":predicted_pi.numpy()}
    for name,prediction in predictions.items():
        delta=prediction-baseline
        cross=2*np.sum(e*delta,axis=1)
        quadratic=np.sum(delta**2,axis=1)
        mse=np.mean((prediction-y)**2,axis=1)
        mse_mean=np.mean(e**2,axis=1)
        if np.max(np.abs((cross+quadratic)/y.shape[1]-(mse-mse_mean)))>1e-10:
            raise ValueError("same-weight local error decomposition invalid")
        physical=prediction*zscale+zmean
        if retained is not None:
            full=np.empty((len(q),len(retained)+len(removed)))
            full[:,retained]=physical
            full[:,removed]=fixed
            physical=full
        residual=np.asarray([np.linalg.norm(physics.residual(zz,qq))/
                             math.sqrt(physics.state_dimension)
                             for zz,qq in zip(physical,q)])
        records[name]={"mse":float(mse.mean()),
                       "residual_mean":float(residual.mean()),
                       "cross_mse":float(cross.mean()/y.shape[1]),
                       "quadratic_mse":float(quadratic.mean()/y.shape[1]),
                       "beneficial_fraction":float(np.mean(mse<mse_mean))}
        vectors[f"prediction_{name}"]=prediction
        vectors[f"cross_{name}"]=cross
        vectors[f"quadratic_{name}"]=quadratic
    folder_out=output/system/activation/str(seed)
    folder_out.mkdir(parents=True,exist_ok=False)
    vector_path=folder_out/"vectors.npz"
    np.savez_compressed(vector_path,**vectors)
    result={"protocol":("GEOMETRY_ALIGNED_ORACLE_VALIDATION_V1"
                        if model_kind=="geometry_aligned" else
                        "CENTERED_ORIGINAL_ORACLE_VALIDATION_V1"),
            "system":system,"activation":activation,"seed":seed,
            "n":len(q),"rho_prediction_rmse":float(np.mean((predicted_rho.numpy()-rt)**2)**.5),
            "pi_prediction_rmse":float(np.mean((predicted_pi.numpy()-pt)**2)**.5),
            "rho_oracle_sd":float(rt.std()),"pi_oracle_sd":float(pt[:,0].std()),
            "interventions":records,
            "sources":{"checkpoint":sha(folder/"checkpoint.pt"),
                       "oracle":sha(oracle_path),"vectors":sha(vector_path)}}
    (folder_out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--system",required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--model-kind",choices=("standard","geometry_aligned"),default="standard")
    a=p.parse_args()
    result=evaluate(a.root.resolve(),a.out.resolve(),a.system,a.seed,a.model_kind)
    print(json.dumps({"system":result["system"],"seed":result["seed"],
                      "mean_mse":result["interventions"]["mean"]["mse"],
                      "predicted_mse":result["interventions"]["predicted"]["mse"],
                      "oracle_mse":result["interventions"]["oracle"]["mse"]},indent=2))


if __name__=="__main__":main()
