"""Train a same-backbone Softplus DeepONet with a counted residual loss."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_ieee_activation_sweep_v5 import make_variant
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.torch_ieee_residual import IEEE118TorchResidual


CONFIG = ROOT / "configs/gypj_e06_ieee_residual_control_v9.json"
PARENT = ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
MANIFEST = ROOT / "configs/gypj_e06_ieee_residual_control_locked_v9.json"
STATUS = "LOCKED_E06_IEEE_SOFTPLUS_RESIDUAL_CONTROL_V9"


def network(seed, raw):
    return make_variant("softplus", "original", seed, raw, None)


def prepare(path: Path):
    if path.exists(): raise FileExistsError(path)
    config, parent = json.loads(CONFIG.read_text()), json.loads(PARENT.read_text())
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (config["status"] != "PRESPECIFIED_SAME_SOFTPLUS_DEEPONET_RESIDUAL_CONTROL" or
            parent["status"] != "LOCKED_E06_IEEE_SAME_DEEPONET_ACTIVATION_V5" or
            parent["source_hashes"]["indices"] != sha(INDICES) or
            parent["source_hashes"]["dataset"] != sha(dataset) or
            parent["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("residual control is not bound to locked cohort")
    jobs=[]
    for seed in config["seeds"]:
        model=network(seed,raw); expected,=(j for j in parent["jobs"] if j["seed"]==seed)
        if state_sha(model.state_dict()) != expected["initial_backbone_sha256"]: raise ValueError("paired backbone differs")
        jobs.append({"seed":seed,"initial_backbone_sha256":expected["initial_backbone_sha256"],"trainable_parameters":sum(p.numel() for p in model.parameters()),"extra_residual_calls_per_batch":1})
    manifest=copy.deepcopy(parent); manifest["status"]=STATUS; manifest["config"]=config; manifest["jobs"]=jobs
    manifest["source_hashes"]["config"]=sha(CONFIG); manifest["source_hashes"]["indices"]=sha(INDICES)
    manifest["parent_v5_manifest_sha256"]=sha(PARENT); manifest["v9_runner_sha256"]=sha(Path(__file__))
    manifest["physics_code_sha256"]=sha(ROOT/"rebuttal/torch_ieee_residual.py"); manifest["test_or_holdout_used_for_selection"]=False
    path.write_text(json.dumps(manifest,indent=2)+"\n"); return manifest


def train(path: Path, output: Path, seed: int, device: str):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8": raise ValueError("deterministic CUDA workspace required")
    manifest=json.loads(path.read_text()); config=manifest["config"]
    if (manifest["status"]!=STATUS or manifest["source_hashes"]["config"]!=sha(CONFIG) or manifest["parent_v5_manifest_sha256"]!=sha(PARENT) or manifest["v9_runner_sha256"]!=sha(Path(__file__)) or manifest["physics_code_sha256"]!=sha(ROOT/"rebuttal/torch_ieee_residual.py") or seed not in config["seeds"]): raise ValueError("unlocked residual job")
    raw,_,_,_,projector,dataset,geometry,_=system_arrays("ieee118_acpf")
    with np.load(INDICES,allow_pickle=False) as saved: subset=saved["train_indices"].astype(int)
    model=network(seed,raw).to(device).float(); expected,=(j for j in manifest["jobs"] if j["seed"]==seed)
    if state_sha(model.state_dict()) != expected["initial_backbone_sha256"]: raise ValueError("initial state differs")
    x=((raw["q"]-raw["q_mean"])/raw["q_scale"]).astype(np.float32); y=((raw["z"]-raw["z_mean"])/raw["z_scale"]).astype(np.float32)
    q=raw["q"].astype(np.float64); xv=torch.as_tensor(x[raw["val"].astype(int)],device=device); yv=torch.as_tensor(y[raw["val"].astype(int)],device=device)
    residual=IEEE118TorchResidual(raw["retained_output_indices"],raw["removed_output_indices"],raw["fixed_output_values"]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config["epochs"],eta_min=config["lr_min"])
    def val():
        model.eval()
        with torch.no_grad(): return float(np.mean([((model(xv[i:i+256])-yv[i:i+256]).square().mean().item()) for i in range(0,len(xv),256)]))
    best,best_epoch=val(),-1; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; started=time.perf_counter(); residual_calls=0
    for epoch in range(config["epochs"]):
        order=np.random.default_rng(seed*1000003+epoch).permutation(len(subset)); model.train()
        for start in range(0,len(subset),config["batch_size"]):
            ids=subset[order[start:start+config["batch_size"]]]; xb=torch.as_tensor(x[ids],device=device); yb=torch.as_tensor(y[ids],device=device); qb=torch.as_tensor(q[ids],dtype=torch.float64,device=device)
            optimizer.zero_grad(set_to_none=True); prediction=model(xb); loss=(prediction-yb).square().mean(); physical=prediction.to(torch.float64)*torch.as_tensor(raw["z_scale"],device=device)+torch.as_tensor(raw["z_mean"],device=device); loss=loss+config["physics_loss_weight"]*residual(physical,qb).square().mean(); residual_calls+=1; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        scheduler.step(); value=val()
        if value<best: best,best_epoch=value,epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        elif epoch-best_epoch>=config["patience"]: break
    folder=output/str(seed); folder.mkdir(parents=True); checkpoint=folder/"checkpoint.pt"; torch.save({"state_dict":best_state,"seed":seed,"status":STATUS},checkpoint)
    report={"status":STATUS,"seed":seed,"best_validation_mse":best,"best_epoch":best_epoch,"epochs_completed":epoch+1,"training_wall_sec":time.perf_counter()-started,"trainable_parameters":sum(p.numel() for p in model.parameters()),"extra_residual_calls":residual_calls,"manifest_sha256":sha(path),"checkpoint_sha256":sha(checkpoint),"test_or_holdout_used_for_selection":False,"geometry_gate_certified":False,"scope":manifest["scope"]}; (folder/"metrics.json").write_text(json.dumps(report,indent=2)+"\n"); return report


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--prepare",action="store_true"); parser.add_argument("--manifest",type=Path,default=MANIFEST); parser.add_argument("--out",type=Path); parser.add_argument("--seed",type=int); parser.add_argument("--device",default="cuda:1"); args=parser.parse_args()
    result=prepare(args.manifest.resolve()) if args.prepare else train(args.manifest.resolve(),args.out.resolve(),args.seed,args.device); print(json.dumps({"status":result["status"],"seed":result.get("seed"),"best_validation_mse":result.get("best_validation_mse")},indent=2))


if __name__=="__main__": main()
