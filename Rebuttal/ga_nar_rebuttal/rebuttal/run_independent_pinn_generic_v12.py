"""Train the capacity-matched generic adapter on the independent PINN."""
from __future__ import annotations
import argparse,json,os,time
from pathlib import Path
import numpy as np,torch
from rebuttal.independent_pinn_ieee_v10 import IndependentPINNWithGANR
from rebuttal.run_e06_same_backbone import generic_projector
from rebuttal.run_e06_joint_operator import ROOT,sha,system_arrays
from rebuttal.torch_ieee_residual import IEEE118TorchResidual
CONFIG=ROOT/"configs/gypj_e06_independent_pinn_generic_v12.json"; PARENT=ROOT/"configs/gypj_e06_ieee_independent_pinn_locked_v10.json"; INDICES=ROOT/"configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"; MANIFEST=ROOT/"configs/gypj_e06_independent_pinn_generic_locked_v12.json"; STATUS="LOCKED_E06_INDEPENDENT_PINN_GENERIC_V12"
def prepare(path):
 if path.exists(): raise FileExistsError(path)
 cfg=json.loads(CONFIG.read_text()); parent=json.loads(PARENT.read_text()); raw,_,_,_,projector,dataset,geometry,_=system_arrays('ieee118_acpf'); generic=generic_projector(projector,'ieee118_acpf',0); count=sum(p.numel() for p in IndependentPINNWithGANR(projector).parameters())
 jobs=[]
 for seed in cfg['seeds']: jobs.append({'seed':seed,'trainable_parameters':count,'ganr_adapter_parameters':count-340646})
 m={'status':STATUS,'config':cfg,'jobs':jobs,'source_hashes':{'config':sha(CONFIG),'indices':sha(INDICES),'dataset':sha(dataset),'geometry':sha(geometry),'runner':sha(Path(__file__)),'physics_code':sha(ROOT/'rebuttal/torch_ieee_residual.py'),'ganr_wrapper':sha(ROOT/'rebuttal/operator_backbone_ganar.py')},'parent_v10_manifest_sha256':sha(PARENT),'generic_projector_seed':0,'generic_projector_sha256':sha(ROOT/'rebuttal/run_e06_same_backbone.py'),'test_or_holdout_used_for_selection':False,'scope':cfg['scope']}; path.write_text(json.dumps(m,indent=2)+'\n'); return m
def train(path,output,seed,device):
 if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8': raise ValueError('deterministic workspace required')
 m=json.loads(path.read_text()); cfg=m['config']; raw,_,_,_,physical_projector,_,_,_=system_arrays('ieee118_acpf'); projector=generic_projector(physical_projector,'ieee118_acpf',0)
 with np.load(INDICES,allow_pickle=False) as saved: subset=saved['train_indices'].astype(int)
 x=((raw['q']-raw['q_mean'])/raw['q_scale']).astype(np.float32); y=((raw['z']-raw['z_mean'])/raw['z_scale']).astype(np.float32); q=raw['q'].astype(np.float64); device=torch.device(device); xv=torch.as_tensor(x[raw['val'].astype(int)],device=device); yv=torch.as_tensor(y[raw['val'].astype(int)],device=device); model=IndependentPINNWithGANR(projector).to(device).float(); residual=IEEE118TorchResidual(raw['retained_output_indices'],raw['removed_output_indices'],raw['fixed_output_values']).to(device); optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,weight_decay=1e-5); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg['epochs'],eta_min=1e-5); best,best_epoch=float('inf'),-1; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; started=time.perf_counter(); calls=0
 def val():
  model.eval();
  with torch.no_grad(): return float(np.mean([((model(xv[i:i+256])-yv[i:i+256]).square().mean().item()) for i in range(0,len(xv),256)]))
 best=val()
 for epoch in range(cfg['epochs']):
  order=np.random.default_rng(seed*1000003+epoch).permutation(len(subset)); model.train()
  for start in range(0,len(subset),cfg['batch_size']):
   ids=subset[order[start:start+cfg['batch_size']]]; xb=torch.as_tensor(x[ids],device=device); yb=torch.as_tensor(y[ids],device=device); qb=torch.as_tensor(q[ids],dtype=torch.float64,device=device); optimizer.zero_grad(set_to_none=True); pred=model(xb); phys=pred.to(torch.float64)*torch.as_tensor(raw['z_scale'],device=device)+torch.as_tensor(raw['z_mean'],device=device); loss=(pred-yb).square().mean()+cfg['physics_loss_weight']*residual(phys,qb).square().mean(); calls+=1; loss.backward(); torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.0); optimizer.step()
  scheduler.step(); value=val()
  if value<best: best,best_epoch=value,epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  elif epoch-best_epoch>=200: break
 folder=output/str(seed); folder.mkdir(parents=True); checkpoint=folder/'checkpoint.pt'; torch.save({'state_dict':best_state,'seed':seed,'status':STATUS},checkpoint); report={'status':STATUS,'seed':seed,'best_validation_mse':best,'best_epoch':best_epoch,'epochs_completed':epoch+1,'training_wall_sec':time.perf_counter()-started,'trainable_parameters':sum(p.numel() for p in model.parameters()),'extra_residual_calls':calls,'manifest_sha256':sha(path),'checkpoint_sha256':sha(checkpoint),'test_or_holdout_used_for_selection':False,'scope':m['scope']}; (folder/'metrics.json').write_text(json.dumps(report,indent=2)+'\n'); return report
def main():
 p=argparse.ArgumentParser(); p.add_argument('--prepare',action='store_true'); p.add_argument('--manifest',type=Path,default=MANIFEST); p.add_argument('--out',type=Path); p.add_argument('--seed',type=int); p.add_argument('--device',default='cuda:1'); a=p.parse_args(); r=prepare(a.manifest.resolve()) if a.prepare else train(a.manifest.resolve(),a.out.resolve(),a.seed,a.device); print(json.dumps({k:r.get(k) for k in ('status','seed','best_validation_mse','trainable_parameters')},indent=2))
if __name__=='__main__': main()
