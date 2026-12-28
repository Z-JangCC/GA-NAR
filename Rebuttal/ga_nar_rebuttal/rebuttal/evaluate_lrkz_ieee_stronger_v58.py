"""Evaluate V57 IEEE controls on V58 and retain complete paired vectors."""
from __future__ import annotations
import argparse, hashlib, json, math, statistics
from pathlib import Path
import numpy as np, torch
from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_kuramoto_stronger_v55 import ACTIVATIONS, VARIANTS, BUDGET

def sha(p):
    h=hashlib.sha256();
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()

def evaluate(root, config_path, output):
    config=json.loads(Path(config_path).read_text()); train_path=root/config["training_protocol"]
    train=json.loads(train_path.read_text()); label_root=root/config["model_source"].replace("TRAIN_V57","HOLDOUT_V58")
    label_path=label_root/"labels.npz"; summary_path=label_root/"summary.json"; model_root=root/config["model_source"]
    summary=json.loads(summary_path.read_text()); launch=json.loads((model_root/"launch_summary.json").read_text())
    if config["status"]!="LOCKED_BEFORE_V57_MODEL_COMPLETION_AND_V58_LABELS" or summary["status"]!="LRKZ_V58_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED" or launch["passed_processes"]!=54 or summary["model_evaluation_started"] or summary["source_hashes"]["labels"]!=sha(label_path): raise ValueError("V58 source invalid")
    if output.exists() and any(output.iterdir()): raise FileExistsError(output)
    dataset=root/train["dataset"]
    with np.load(dataset,allow_pickle=False) as d:
        qmean,qscale,zmean,zscale=(d[k] for k in ("q_mean","q_scale","z_mean","z_scale")); retained,removed=(d[k].astype(int) for k in ("retained_output_indices","removed_output_indices")); fixed=d["fixed_output_values"]; outdim=d["original_output_dimension"]
    with np.load(label_path,allow_pickle=False) as d: q,z=d["q"],d["z"]
    with np.load(root/"rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz",allow_pickle=False) as d: projectors=d["projectors"]
    x=((q-qmean)/qscale).astype(np.float32); target=((z[:,retained]-zmean)/zscale).astype(np.float32); physics=make_system("ieee118_acpf"); torch.set_num_threads(4); rows=[]
    for activation in ACTIVATIONS:
      for variant in VARIANTS:
       for seed in [0,1,2]:
        folder=model_root/activation/variant/str(seed); cp=folder/"checkpoint.pt"; mp=folder/"metrics.json"; m=json.loads(mp.read_text()); idx=seed+1 if variant=="projector_random" else 0
        if m["source_hashes"]["checkpoint"]!=sha(cp) or m["source_hashes"]["dataset"]!=sha(dataset) or m["source_hashes"]["targets"]!=sha(root/"rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz") or m["test_used_for_training_or_selection"]: raise ValueError("V57 checkpoint invalid")
        model=PaperFaithfulGANR(99,180,projectors[idx],activation,adapter_scale=BUDGET["adapter_scale"]); model.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["state_dict"],strict=True); model=model.double().eval()
        with torch.no_grad(): pred=np.concatenate([model(torch.from_numpy(x[s:s+256]).double()).numpy() for s in range(0,len(x),256)])
        physical=np.empty((len(q),int(outdim))); physical[:,retained]=pred*zscale+zmean; physical[:,removed]=fixed; residual=np.asarray([np.linalg.norm(physics.residual(a,b))/math.sqrt(physics.state_dimension) for a,b in zip(physical,q)])
        out=output/activation/variant/str(seed); out.mkdir(parents=True); vp=out/"predictions.npz"; np.savez_compressed(vp,prediction_std=pred,physical_prediction=physical,physical_residuals=residual)
        rows.append({"activation":activation,"variant":variant,"seed":seed,"mse_std":float(np.mean((pred-target)**2)),"nrmse_std":float(np.sqrt(np.sum((pred-target)**2)/np.sum((target-target.mean(0))**2))),"residual_mean":float(residual.mean()),"checkpoint_sha256":sha(cp),"training_metrics_sha256":sha(mp),"labels_sha256":sha(label_path),"prediction_vectors_sha256":sha(vp)})
    lookup={(r["activation"],r["variant"],r["seed"]):r for r in rows}; paired=[]
    for a in ACTIVATIONS:
      for s in [0,1,2]:
       p=lookup[(a,"physics_true",s)]
       for v in VARIANTS[1:]:
        c=lookup[(a,v,s)]; paired.append({"activation":a,"seed":s,"comparator":v,"control_minus_physical_mse":c["mse_std"]-p["mse_std"],"control_minus_physical_residual":c["residual_mean"]-p["residual_mean"]})
    summaries=[]
    for a in ACTIVATIONS:
      for v in VARIANTS:
       part=[lookup[(a,v,s)] for s in [0,1,2]]; summaries.append({"activation":a,"variant":v,"mse_mean":statistics.mean(x["mse_std"] for x in part),"mse_sample_sd":statistics.stdev(x["mse_std"] for x in part),"residual_mean":statistics.mean(x["residual_mean"] for x in part),"residual_sample_sd":statistics.stdev(x["residual_mean"] for x in part)})
    report={"status":"LRKZ_V58_IEEE_STRONGER_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED","models":54,"settings":6,"paired_rows":36,"rows":rows,"paired":paired,"summaries":summaries,"model_selection_used_holdout":False,"revised_source_numeric_gate_pass":True,"original_appendix_j_certified":False,"source_hashes":{"config":sha(config_path),"train_config":sha(train_path),"labels":sha(label_path),"labels_summary":sha(summary_path),"targets":sha(root/"rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"),"dataset":sha(dataset),"evaluator_code":sha(Path(__file__))}}
    output.mkdir(parents=True,exist_ok=True); (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n"); return report

def main():
 p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--config",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args(); r=evaluate(a.root.resolve(),a.config.resolve(),a.out.resolve()); print(json.dumps({"status":r["status"],"models":r["models"]},indent=2))
if __name__=="__main__": main()
