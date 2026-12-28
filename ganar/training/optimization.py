from __future__ import annotations
import math,time
import numpy as np, torch
from ..protocol.rng import seed_everything,scientific_rng
from .initialization import initialize_registered
from .losses import prediction_loss,intensity_loss,allocation_loss

CANDIDATES={
 'O01':dict(warmup=50,final_int=1.0,final_alloc=1.0,normalize=False,pcgrad=False,branch_scale=1.0),
 'O02':dict(warmup=50,final_int=.25,final_alloc=.25,normalize=False,pcgrad=False,branch_scale=1.0),
 'O03':dict(warmup=50,final_int=.5,final_alloc=.5,normalize=False,pcgrad=False,branch_scale=.1),
 'O04':dict(warmup=50,final_int=1.0,final_alloc=1.0,normalize=True,pcgrad=False,branch_scale=1.0),
 'O05':dict(warmup=0,final_int=1.0,final_alloc=1.0,normalize=True,pcgrad=True,branch_scale=1.0),
 'O06':dict(warmup=100,final_int=.5,final_alloc=.5,normalize=False,pcgrad=False,branch_scale=.1),
 'O10':dict(warmup=50,final_int=.5,final_alloc=.25,normalize=False,pcgrad=False,branch_scale=.1),
 'O11':dict(warmup=100,final_int=.1,final_alloc=.1,normalize=False,pcgrad=False,branch_scale=.1),
 'O12':dict(warmup=150,final_int=.1,final_alloc=.1,normalize=False,pcgrad=False,branch_scale=.1,lr_max=2e-4,lr_min=1e-5),
 # Paired activation protocol v2: validation-selected warm-start adaptation
 # schedules. Architecture and objective terms are unchanged.
 'O13':dict(warmup=25,final_int=.25,final_alloc=.25,normalize=False,pcgrad=False,branch_scale=.01,lr_max=5e-4,lr_min=5e-6),
 'O14':dict(warmup=0,final_int=.1,final_alloc=.1,normalize=False,pcgrad=False,branch_scale=.01,lr_max=3e-4,lr_min=5e-6),
 'O15':dict(warmup=50,final_int=1.0,final_alloc=.25,normalize=False,pcgrad=False,branch_scale=.01,lr_max=3e-4,lr_min=5e-6),
 'O16':dict(warmup=100,final_int=.25,final_alloc=.5,normalize=False,pcgrad=False,branch_scale=.05,lr_max=1e-3,lr_min=1e-5),
 'O17':dict(warmup=50,final_int=.1,final_alloc=.1,normalize=False,pcgrad=False,branch_scale=.01,lr_max=2e-4,lr_min=1e-6),
 'O18':dict(warmup=0,final_int=.5,final_alloc=.5,normalize=False,pcgrad=False,branch_scale=.001,lr_max=1e-4,lr_min=1e-6),
 'O19':dict(warmup=0,final_int=0.0,final_alloc=0.0,normalize=False,pcgrad=False,branch_scale=.001,lr_max=3e-4,lr_min=1e-6),
 'O20':dict(warmup=0,final_int=0.0,final_alloc=0.0,normalize=False,pcgrad=False,branch_scale=.1,lr_max=5e-4,lr_min=1e-6),
}
def candidate_spec(candidate_id): return dict(CANDIDATES[candidate_id])
def _weights(spec,epoch):
    ramp=0.0 if epoch<spec['warmup'] else min(1.0,(epoch-spec['warmup']+1)/max(1,50)) if spec['warmup'] else 1.0
    return spec['final_int']*ramp,spec['final_alloc']*ramp
def _pcgrad(losses,params):
    grads=[]
    for loss in losses:
        gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        grads.append([torch.zeros_like(p) if g is None else g.detach().clone() for p,g in zip(params,gs)])
    for i in range(len(grads)):
        for j in range(len(grads)):
            if i==j: continue
            dot=sum(torch.sum(a*b) for a,b in zip(grads[i],grads[j])); denom=sum(torch.sum(b*b) for b in grads[j])+1e-12
            if dot<0: grads[i]=[a-dot/denom*b for a,b in zip(grads[i],grads[j])]
    return [sum(gs[k] for gs in grads) for k in range(len(params))]
def train_optimization_candidate(model,candidate_id,x_train,y_train,x_val,y_val,x_geometry,rho_target,pi_target,seed=0,epochs=400,device=None,use_int=True,use_alloc=True,initialize_model=True):
    seed_everything(seed); spec=candidate_spec(candidate_id); device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=(initialize_registered(model) if initialize_model else model).to(device).float();
    if hasattr(model,'zero_residual'): model.zero_residual()
    if spec['branch_scale']!=1 and hasattr(model,'br'):
        with torch.no_grad(): model.br.out.weight.mul_(spec['branch_scale']); model.bc.out.weight.mul_(spec['branch_scale'])
    lr_max=spec.get('lr_max',1e-3); lr_min=spec.get('lr_min',1e-5); opt=torch.optim.AdamW(model.parameters(),lr=lr_max,weight_decay=1e-5,foreach=False,fused=False); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=lr_min); params=[p for p in model.parameters() if p.requires_grad]; xt=torch.as_tensor(x_train,dtype=torch.float32,device=device); yt=torch.as_tensor(y_train,dtype=torch.float32,device=device); xv=torch.as_tensor(x_val,dtype=torch.float32,device=device); yv=torch.as_tensor(y_val,dtype=torch.float32,device=device); xg=torch.as_tensor(x_geometry,dtype=torch.float32,device=device); rt=torch.as_tensor(rho_target,dtype=torch.float32,device=device); pt=torch.as_tensor(pi_target,dtype=torch.float32,device=device); n=len(xt); ng=len(xg); best=float('inf'); best_epoch=-1; best_state=None; hist=[]; ema_i=1.; ema_a=1.; t0=time.time()
    for epoch in range(epochs):
        rng=scientific_rng('optimization_minibatch',f'{candidate_id}|{seed}|{epoch}'); order=rng.permutation(n); gorder=rng.permutation(ng); steps=math.ceil(n/256); wi,wa=_weights(spec,epoch); running=0.
        for step in range(steps):
            ids=np.asarray([order[(step*256+j)%n] for j in range(256)]); gids=np.asarray([gorder[(step*256+j)%ng] for j in range(256)]); xb=xt[torch.as_tensor(ids,device=device)]; yb=yt[torch.as_tensor(ids,device=device)]; xgb=xg[torch.as_tensor(gids,device=device)]; rg=rt[torch.as_tensor(gids,device=device)]; pg=pt[torch.as_tensor(gids,device=device)]; opt.zero_grad(set_to_none=True); op=model(xb,return_aux=True); pred=op[0]; og=model(xgb,return_aux=True); li=intensity_loss(og[1],rg); la=allocation_loss(og[2],pg); lp=prediction_loss(pred,yb)
            if not use_int: li=li*0
            if not use_alloc: la=la*0
            if spec['normalize']:
                ema_i=.99*ema_i+.01*float(li.detach()); ema_a=.99*ema_a+.01*float(la.detach()); li=li/(ema_i+1e-12); la=la/(ema_a+1e-12)
            losses=[lp,wi*li,wa*la]
            if spec['pcgrad']:
                grads=_pcgrad(losses,params)
                for p,g in zip(params,grads): p.grad=g.clone()
            else:
                sum(losses).backward()
            torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); running+=float(sum(losses).detach())
        sched.step(); model.eval(); vals=[]
        with torch.no_grad():
            for st in range(0,len(xv),256): vals.append(float(torch.mean((model(xv[st:st+256])-yv[st:st+256])**2)))
        vl=float(np.mean(vals)); hist.append({'epoch':epoch,'train_loss':running/steps,'val_pred':vl,'lambda_int':wi,'lambda_alloc':wa})
        if vl<best: best=vl;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=50: break
        model.train()
    if best_state is not None:model.load_state_dict(best_state)
    return model,{'candidate_id':candidate_id,'best_val':best,'best_epoch':best_epoch,'epochs_completed':len(hist),'history':hist,'wall_time':time.time()-t0,'device':str(device),'order_namespace':'optimization_minibatch'}
