"""Independent parameter-to-state PINN MLP for the GypJ baseline series."""

from __future__ import annotations
import argparse, copy, json, os, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.torch_ieee_residual import IEEE118TorchResidual
from rebuttal.operator_backbone_ganar import SubspaceModulator

CONFIG=ROOT/"configs/gypj_e06_ieee_independent_pinn_v10.json"; PARENT=ROOT/"configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json"; INDICES=ROOT/"configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"; MANIFEST=ROOT/"configs/gypj_e06_ieee_independent_pinn_locked_v10.json"; STATUS="LOCKED_E06_INDEPENDENT_PINN_MLP_V10"

class IndependentPINN(nn.Module):
    def __init__(self,width=293,layers=4):
        super().__init__(); blocks=[nn.Linear(99,width),nn.Tanh()]
        for _ in range(layers-1): blocks.extend([nn.Linear(width,width),nn.Tanh()])
        blocks.append(nn.Linear(width,180)); self.net=nn.Sequential(*blocks)
    def forward(self,x): return self.net(x)

class IndependentPINNWithGANR(nn.Module):
    """The same independent PINN MLP with GA-NAR at its four Tanh blocks."""
    def __init__(self, projector, width=293, layers=4, adapter_scale=0.005):
        super().__init__()
        self.input = nn.Linear(99, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(layers - 1))
        self.output = nn.Linear(width, 180)
        self.modulator = SubspaceModulator(99, (width,) * layers,
                                            projector, adapter_scale=adapter_scale)
    def forward(self, x, *, return_aux=False):
        state = self.modulator.prepare(x)
        h = self.input(x)
        h = torch.tanh(h + self.modulator.shift(h, 0, state))
        for layer, linear in enumerate(self.hidden, start=1):
            h = linear(h)
            h = torch.tanh(h + self.modulator.shift(h, layer, state))
        result = self.output(h)
        return (result, state[2]) if return_aux else result

def prepare(path:Path):
    if path.exists(): raise FileExistsError(path)
    cfg=json.loads(CONFIG.read_text()); parent=json.loads(PARENT.read_text()); raw,_,_,_,_,dataset,geometry,_=system_arrays('ieee118_acpf'); model=IndependentPINN(); count=sum(p.numel() for p in model.parameters())
    if cfg['status']!='PRESPECIFIED_INDEPENDENT_PINN_MLP_CONTROL' or parent['source_hashes']['indices']!=sha(INDICES) or parent['source_hashes']['dataset']!=sha(dataset) or parent['source_hashes']['geometry']!=sha(geometry): raise ValueError('independent PINN lock mismatch')
    jobs=[]
    for seed in cfg['seeds']:
        torch.manual_seed(2026111010+seed); jobs.append({'seed':seed,'trainable_parameters':count,'original_deeponet_parameters':340982})
    manifest={'status':STATUS,'config':cfg,'jobs':jobs,'source_hashes':{'config':sha(CONFIG),'indices':sha(INDICES),'dataset':sha(dataset),'geometry':sha(geometry),'runner':sha(Path(__file__)),'physics_code':sha(ROOT/'rebuttal/torch_ieee_residual.py')},'parent_v5_manifest_sha256':sha(PARENT),'test_or_holdout_used_for_selection':False,'geometry_gate_certified':False,'scope':cfg['scope']}; path.write_text(json.dumps(manifest,indent=2)+'\n'); return manifest

def train(path:Path,output:Path,seed:int,device:str):
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8': raise ValueError('deterministic workspace required')
    m=json.loads(path.read_text()); cfg=m['config']; raw,_,_,_,_,dataset,geometry,_=system_arrays('ieee118_acpf')
    if m['status']!=STATUS or m['source_hashes']['config']!=sha(CONFIG) or m['parent_v5_manifest_sha256']!=sha(PARENT) or m['source_hashes']['runner']!=sha(Path(__file__)) or m['source_hashes']['physics_code']!=sha(ROOT/'rebuttal/torch_ieee_residual.py'): raise ValueError('unlocked independent PINN')
    with np.load(INDICES,allow_pickle=False) as saved: subset=saved['train_indices'].astype(int)
    x=((raw['q']-raw['q_mean'])/raw['q_scale']).astype(np.float32); y=((raw['z']-raw['z_mean'])/raw['z_scale']).astype(np.float32); q=raw['q'].astype(np.float64); xv=torch.as_tensor(x[raw['val'].astype(int)],device=device); yv=torch.as_tensor(y[raw['val'].astype(int)],device=device)
    model=IndependentPINN().to(device).float(); residual=IEEE118TorchResidual(raw['retained_output_indices'],raw['removed_output_indices'],raw['fixed_output_values']).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg['epochs'],eta_min=1e-5); started=time.perf_counter(); calls=0
    def val():
        model.eval();
        with torch.no_grad(): return float(np.mean([((model(xv[i:i+256])-yv[i:i+256]).square().mean().item()) for i in range(0,len(xv),256)]))
    best,best_epoch=val(),-1; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    for epoch in range(cfg['epochs']):
        order=np.random.default_rng(seed*1000003+epoch).permutation(len(subset)); model.train()
        for start in range(0,len(subset),cfg['batch_size']):
            ids=subset[order[start:start+cfg['batch_size']]]; xb=torch.as_tensor(x[ids],device=device); yb=torch.as_tensor(y[ids],device=device); qb=torch.as_tensor(q[ids],dtype=torch.float64,device=device); optimizer.zero_grad(set_to_none=True); pred=model(xb); phys=pred.to(torch.float64)*torch.as_tensor(raw['z_scale'],device=device)+torch.as_tensor(raw['z_mean'],device=device); loss=(pred-yb).square().mean()+cfg['physics_loss_weight']*residual(phys,qb).square().mean(); calls+=1; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        scheduler.step(); value=val()
        if value<best: best,best_epoch=value,epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        elif epoch-best_epoch>=200: break
    folder=output/str(seed); folder.mkdir(parents=True); checkpoint=folder/'checkpoint.pt'; torch.save({'state_dict':best_state,'seed':seed,'status':STATUS},checkpoint); report={'status':STATUS,'seed':seed,'best_validation_mse':best,'best_epoch':best_epoch,'epochs_completed':epoch+1,'training_wall_sec':time.perf_counter()-started,'trainable_parameters':sum(p.numel() for p in model.parameters()),'extra_residual_calls':calls,'manifest_sha256':sha(path),'checkpoint_sha256':sha(checkpoint),'test_or_holdout_used_for_selection':False,'scope':m['scope']}; (folder/'metrics.json').write_text(json.dumps(report,indent=2)+'\n'); return report

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prepare',action='store_true'); p.add_argument('--manifest',type=Path,default=MANIFEST); p.add_argument('--out',type=Path); p.add_argument('--seed',type=int); p.add_argument('--device',default='cuda:1'); a=p.parse_args(); r=prepare(a.manifest.resolve()) if a.prepare else train(a.manifest.resolve(),a.out.resolve(),a.seed,a.device); print(json.dumps({k:r.get(k) for k in ('status','seed','best_validation_mse','trainable_parameters')},indent=2))
if __name__=='__main__': main()
