from __future__ import annotations
import argparse,hashlib,json,math,statistics
from pathlib import Path
import numpy as np,torch
from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_kuramoto_stronger_v55 import ACTIVATIONS,VARIANTS,BUDGET
def sha(p):
 h=hashlib.sha256();
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--config",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();root=a.root.resolve();c=json.loads(a.config.read_text());train=json.loads((root/c["training_protocol"]).read_text());model_root=root/c["model_source"]; labels_root=root/"rebuttal_runs/LRKZ_KURAMOTO_FIXED_EPOCH_HOLDOUT_V60";lp=labels_root/"labels.npz"; ls=json.loads((labels_root/"summary.json").read_text());target_path=root/train["source_targets"]
 if ls["status"]!="LRKZ_V60_NEW_FIXED_EPOCH_KURAMOTO_LABELS_UNEVALUATED" or ls["model_evaluation_started"]:raise ValueError("V60 labels invalid")
 if a.out.exists() and any(a.out.iterdir()):raise FileExistsError(a.out)
 with np.load(root.parent.parent/"GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/kuramoto64/dataset.npz",allow_pickle=False) as d:qmean,qscale,zmean,zscale=(d[k] for k in ("q_mean","q_scale","z_mean","z_scale"))
 with np.load(lp,allow_pickle=False) as d:q,z=d["q"],d["z"]
 with np.load(target_path,allow_pickle=False) as d:projs=d["projectors"]
 x=((q-qmean)/qscale).astype(np.float32); y=((z-zmean)/zscale).astype(np.float32);torch.set_num_threads(4);rows=[];system=make_system("kuramoto64")
 for act in ACTIVATIONS:
  for var in VARIANTS:
   for seed in [0,1,2]:
    fol=model_root/act/var/str(seed);cp=fol/"checkpoint.pt";mp=fol/"metrics.json";m=json.loads(mp.read_text());idx=seed+1 if var=="projector_random" else 0
    if m["status"]!="LRKZ_V59_KURAMOTO_FIXED_EPOCH_ACTIVE" or m["best_epoch"]!=399:raise ValueError("fixed epoch checkpoint invalid")
    model=PaperFaithfulGANR(63,63,projs[idx],act,adapter_scale=.1);model.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["state_dict"],strict=True);model=model.double().eval()
    with torch.no_grad():pred=np.concatenate([model(torch.from_numpy(x[s:s+256]).double()).numpy() for s in range(0,len(x),256)])
    phys=pred*zscale+zmean;res=np.asarray([np.linalg.norm(system.residual(a,b))/math.sqrt(system.state_dimension) for a,b in zip(phys,q)]);od=a.out/act/var/str(seed);od.mkdir(parents=True);vp=od/"predictions.npz";np.savez_compressed(vp,prediction_std=pred,physical_prediction=phys,physical_residuals=res);rows.append({"activation":act,"variant":var,"seed":seed,"mse_std":float(np.mean((pred-y)**2)),"residual_mean":float(res.mean()),"checkpoint_sha256":sha(cp),"labels_sha256":sha(lp),"prediction_vectors_sha256":sha(vp)})
 lookup={(r["activation"],r["variant"],r["seed"]):r for r in rows};paired=[]
 for act in ACTIVATIONS:
  for seed in [0,1,2]:
   ph=lookup[(act,"physics_true",seed)]
   for var in VARIANTS[1:]:co=lookup[(act,var,seed)];paired.append({"activation":act,"seed":seed,"comparator":var,"control_minus_physical_mse":co["mse_std"]-ph["mse_std"],"control_minus_physical_residual":co["residual_mean"]-ph["residual_mean"]})
 summaries=[]
 for act in ACTIVATIONS:
  for var in VARIANTS:
   part=[lookup[(act,var,s)] for s in [0,1,2]];summaries.append({"activation":act,"variant":var,"mse_mean":statistics.mean(r["mse_std"] for r in part),"residual_mean":statistics.mean(r["residual_mean"] for r in part)})
 report={"status":"LRKZ_V60_FIXED_EPOCH_KURAMOTO_EVALUATED","models":54,"settings":6,"rows":rows,"paired":paired,"summaries":summaries,"model_selection_used_holdout":False,"original_appendix_j_certified":False,"source_hashes":{"config":sha(a.config),"labels":sha(lp),"targets":sha(target_path)}};a.out.mkdir(parents=True,exist_ok=True);(a.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps({"status":report["status"],"models":54},indent=2))
if __name__=="__main__":main()
