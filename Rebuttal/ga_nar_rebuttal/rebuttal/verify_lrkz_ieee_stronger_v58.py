"""Replay V58 IEEE prediction vectors and paired metrics."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from ganar.systems import make_system

def sha(p):
 h=hashlib.sha256();
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""): h.update(b)
 return h.hexdigest()

def verify(root, config_path, out_path):
 c=json.loads(Path(config_path).read_text()); train=json.loads((root/c["training_protocol"]).read_text()); er=root/c["model_source"].replace("TRAIN_V57","EVAL_V58"); report=json.loads((er/"summary.json").read_text()); lr=root/c["model_source"].replace("TRAIN_V57","HOLDOUT_V58"); labels=json.loads((lr/"summary.json").read_text()); lp=lr/"labels.npz"; dataset=root/train["dataset"]
 if report["status"]!="LRKZ_V58_IEEE_STRONGER_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED" or report["models"]!=54 or len(report["paired"])!=36 or report["source_hashes"]["labels"]!=sha(lp) or labels["source_hashes"]["labels"]!=sha(lp) or report["model_selection_used_holdout"]: raise ValueError("V58 report invalid")
 with np.load(dataset,allow_pickle=False) as d: qmean,qscale,zmean,zscale=(d[k] for k in ("q_mean","q_scale","z_mean","z_scale")); retained,removed=(d[k].astype(int) for k in ("retained_output_indices","removed_output_indices")); fixed=d["fixed_output_values"]; outdim=d["original_output_dimension"]
 with np.load(lp,allow_pickle=False) as d: q,z,lab=d["q"],d["z"],d["physical_residuals"]
 physics=make_system("ieee118_acpf"); replay=np.asarray([np.linalg.norm(physics.residual(a,b))/math.sqrt(physics.state_dimension) for a,b in zip(z,q)])
 if not np.allclose(replay,lab,rtol=0,atol=1e-10) or replay.max()>c["physical_residual_max"]: raise ValueError("V58 labels fail replay")
 if len({row.tobytes() for row in np.ascontiguousarray(q)})!=1000: raise ValueError("V58 duplicate inputs")
 for row in report["rows"]:
  vp=er/row["activation"]/row["variant"]/str(row["seed"])/"predictions.npz"
  if row["prediction_vectors_sha256"]!=sha(vp) or row["labels_sha256"]!=sha(lp): raise ValueError("V58 vector hash mismatch")
  with np.load(vp,allow_pickle=False) as d: pred,physical,res=d["prediction_std"],d["physical_prediction"],d["physical_residuals"]
  if not np.allclose(physical[:,retained],pred*zscale+zmean,rtol=0,atol=1e-10) or not np.allclose(res,np.asarray([np.linalg.norm(physics.residual(a,b))/math.sqrt(physics.state_dimension) for a,b in zip(physical,q)]),rtol=0,atol=1e-10): raise ValueError("V58 vector replay mismatch")
 return {"status":"PASS_LRKZ_V58_IEEE_STRONGER_54_CHECKPOINT_VECTOR_REPLAY","models":54,"settings":6,"comparisons":{v:{"physical_residual_mean_cell_wins":sum(sum(x["control_minus_physical_residual"] for x in report["paired"] if x["activation"]==a and x["comparator"]==v)>0 for a in ["relu","gelu","silu","mish","softplus","swiglu"]),"physical_mse_mean_cell_wins":sum(sum(x["control_minus_physical_mse"] for x in report["paired"] if x["activation"]==a and x["comparator"]==v)>0 for a in ["relu","gelu","silu","mish","softplus","swiglu"])} for v in ["projector_random","allocation_uniform"]},"original_appendix_j_certified":False,"source_hashes":{"evaluation":sha(er/"summary.json"),"labels":sha(lp),"verification_code":sha(Path(__file__))}}

def main():
 p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--config",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args(); r=verify(a.root.resolve(),a.config.resolve(),a.out.resolve()); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(r,indent=2)+"\n"); print(json.dumps(r,indent=2))
if __name__=="__main__": main()
