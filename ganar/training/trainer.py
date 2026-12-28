from __future__ import annotations
import time, math, os
import numpy as np
import torch
from ..protocol.rng import seed_everything,scientific_rng
from .losses import combined_loss

def _device(): return torch.device("cuda" if torch.cuda.is_available() and os.environ.get("GANAR_DEVICE","cuda")!="cpu" else "cpu")

def train_model(model,x_train,y_train,x_val,y_val,epochs=400,seed=0,rho_target=None,pi_target=None,x_geometry=None,batch_size=256,lr=1e-3,patience=50,order_namespace="minibatch_order"):
    seed_everything(seed); device=_device(); model.to(device).float(); model.train(); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5,foreach=False,fused=False); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(1,epochs),eta_min=1e-5); best=float('inf'); best_state=None; best_epoch=-1; hist=[]; t0=time.time()
    xt=torch.as_tensor(x_train,dtype=torch.float32,device=device); yt=torch.as_tensor(y_train,dtype=torch.float32,device=device); xv=torch.as_tensor(x_val,dtype=torch.float32,device=device); yv=torch.as_tensor(y_val,dtype=torch.float32,device=device)
    xg=torch.as_tensor(x_geometry if x_geometry is not None else x_train,dtype=torch.float32,device=device); rt=torch.as_tensor(rho_target,dtype=torch.float32,device=device) if rho_target is not None else None; pt=torch.as_tensor(pi_target,dtype=torch.float32,device=device) if pi_target is not None else None
    n=len(xt); ng=len(xg); steps=math.ceil(n/batch_size); agsteps=math.ceil(ng/batch_size)
    for epoch in range(epochs):
        rng=scientific_rng(order_namespace,f"{seed}|{epoch}"); pred_order=rng.permutation(n); geo_order=rng.permutation(ng); running=0.0
        for step in range(steps):
            ids=np.asarray([pred_order[(step*batch_size+j)%n] for j in range(batch_size)]); gids=np.asarray([geo_order[(step*batch_size+j)%ng] for j in range(batch_size)])
            xb=xt[torch.as_tensor(ids,device=device)]; yb=yt[torch.as_tensor(ids,device=device)]; xgb=xg[torch.as_tensor(gids,device=device)]
            opt.zero_grad(set_to_none=True); op=model(xb,return_aux=True) if hasattr(model,'head') else model(xb); pred=op[0] if isinstance(op,tuple) else op; loss=combined_loss(pred,yb)
            if hasattr(model,'head') and (rt is not None or pt is not None):
                og=model(xgb,return_aux=True); rho=og[1]; pi=og[2]; rg=rt[torch.as_tensor(gids,device=device)] if rt is not None else None; pg=pt[torch.as_tensor(gids,device=device)] if pt is not None else None; loss=loss+combined_loss(torch.zeros_like(og[0]),torch.zeros_like(og[0]),rho,rg,pi,pg)-combined_loss(torch.zeros_like(og[0]),torch.zeros_like(og[0]))
            if not torch.isfinite(loss): raise FloatingPointError("neural-run numerical failure: non-finite loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); running+=float(loss.detach())
        scheduler.step(); model.eval(); vals=[]
        with torch.no_grad():
            for start in range(0,len(xv),batch_size): vals.append(float(torch.mean((model(xv[start:start+batch_size])-yv[start:start+batch_size])**2)))
        vl=float(np.mean(vals)); hist.append({"train_loss":running/steps,"val_pred":vl,"epoch":epoch,"lr":opt.param_groups[0]['lr']})
        if vl<best: best=vl; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        elif epoch-best_epoch>=patience: break
        model.train()
    if best_state is not None: model.load_state_dict(best_state)
    return {"best_val":best,"best_epoch":best_epoch,"history":hist,"wall_time":time.time()-t0,"epochs_completed":len(hist),"device":str(device),"order_namespace":order_namespace}

def select_checkpoint(model,history): return model
def cast_evaluation_model_fp64(model): return model.double().eval()
