from __future__ import annotations
import json
from pathlib import Path
import numpy as np, torch
from ..data import load_dataset
from ..systems import make_system
from ..protocol.rng import scientific_rng
from .allocation_fidelity import evaluate_allocator_fidelity
from .realized_geometry import evaluate_realized_geometry

def _model_jvp(model,x,v):
    x=x.detach().requires_grad_(True); y=model(x); return torch.autograd.functional.jvp(lambda u:model(u),x,v,create_graph=False,strict=False)[1].detach()

def neural_probe_scores(model,probe,qs,zs=None,h=0.02,device=None):
    device=device or next(model.parameters()).device; model=model.to(device).double().eval(); x=torch.as_tensor(qs,dtype=torch.float64,device=device); dirs=np.asarray(probe['directions']); hv=np.asarray(probe['hutchinson']); n=len(x); out=np.full((n,8),np.nan)
    for j in range(8):
        nn=torch.as_tensor(dirs[:,j],dtype=torch.float64,device=device); xp=x+h*nn; xm=x-h*nn
        vals=[]
        for v in hv.transpose(1,0,2):
            vv=torch.as_tensor(v,dtype=torch.float64,device=device); jp=_model_jvp(model,xp,vv); jm=_model_jvp(model,xm,vv); vals.append(torch.sum(((jp-jm)/(2*h))**2,dim=1).detach().cpu().numpy())
        out[:,j]=np.mean(vals,axis=0)
    return out

def evaluate_formal_model(system,model,seed,probe_root="data_store/probe",geometry_root="data_store/geometry"):
    bundle=load_dataset(system); xtr,ytr,qtr,ztr=bundle.split_arrays('train'); xv,yv,_,_=bundle.split_arrays('val'); xt,yt,qt,zt=bundle.split_arrays('test'); model=model.double().eval(); device=next(model.parameters()).device
    with torch.no_grad(): pred=model(torch.as_tensor(xt,dtype=torch.float64,device=device)).cpu().numpy()
    mse=float(np.mean((pred-yt)**2)); residuals=[]; sys=make_system(system)
    for pp,qq in zip(pred,qt): residuals.append(np.linalg.norm(sys.residual(bundle.z_stats.inverse(pp),qq))/np.sqrt(sys.state_dimension))
    probe=np.load(Path(probe_root)/system/'probe.npz'); meta=json.loads((Path(geometry_root)/system/'geometry.json').read_text()); qprobe=probe['q']; xprobe=bundle.q_stats.transform(qprobe); physical=probe['sphere_scores']; neural=neural_probe_scores(model,probe,xprobe,None,float(meta['h_rho']),device)
    directions=probe['directions']; rank=int(meta['rank']); pg=np.einsum('nk,nki,nkj->ij',physical,directions,directions)/len(physical); pn=np.einsum('nk,nki,nkj->ij',neural,directions,directions)/len(neural); vg,Vg=np.linalg.eigh((pg+pg.T)/2); vn,Vn=np.linalg.eigh((pn+pn.T)/2); Pgp=Vg[:,-rank:]@Vg[:,-rank:].T; Pnp=Vn[:,-rank:]@Vn[:,-rank:].T; dsub=float(1-np.trace(Pgp@Pnp)/rank); tau_g=physical.mean(1)*qprobe.shape[1]; tau_n=neural.mean(1)*qprobe.shape[1]; dint=float(np.median(np.abs(np.log((tau_n+1e-12)/(tau_g+1e-12))))); out={"system":system,"seed":seed,"mse_std":mse,"mean_physical_residual":float(np.mean(residuals)),"D_sub_pen":dsub,"D_int":dint,"status":"completed"};
    if hasattr(model,'head'):
        with torch.no_grad():
            _,rho_pred,pi_pred,beta_pred=model(
                torch.as_tensor(xprobe,dtype=torch.float64,device=device),
                return_layerwise_aux=True, return_diagnostics=True)
        rho_true=tau_g/(tau_g+float(meta['rho_normalizer'])); alloc=probe['allocation_scores']; alloc_ok=probe['allocation_valid'].all(1); R=rank; tr=R*alloc[:,:4].mean(1); tc=(qprobe.shape[1]-R)*alloc[:,4:].mean(1); pi_true=np.stack([tr/(tr+tc),tc/(tr+tc)],1); fid=evaluate_allocator_fidelity(rho_pred.cpu().numpy(),rho_true,pi_pred.cpu().numpy(),pi_true); out.update(fid)
        # Layer-wise diagnostics use the selected checkpoint only and do not
        # introduce any extra training runs.
        d = getattr(model, '_last_diagnostics', {}) or {}
        if beta_pred is not None:
            beta_np = beta_pred.cpu().numpy()
            uniform = np.full_like(beta_np, 1.0 / beta_np.shape[1])
            beta_used = d.get('beta_used')
            if beta_used is not None:
                beta_np = beta_used.cpu().numpy()
                uniform = np.full_like(beta_np, 1.0 / beta_np.shape[1])
            modulation_tensor = d.get('modulation')
            if modulation_tensor is not None:
                c = modulation_tensor.square().sum(dim=-1) / modulation_tensor.shape[-1]
                out['C_mean'] = c.mean(0).cpu().numpy().tolist()
            out['beta_mean'] = beta_np.mean(0).tolist()
            out['D_beta_unif'] = float(np.mean(np.abs(beta_np-uniform)))
            out['V_beta_state'] = float(np.mean(np.var(beta_np, axis=0)))
        else:
            out.update({'beta_mean':'N/A','D_beta_unif':'N/A','V_beta_state':'N/A'})
        diagnostics = d.get('backbone')
        modulation = d.get('modulation')
        if diagnostics is not None and modulation is not None:
            pre=[]; act=[]
            for layer_diag, mod in zip(diagnostics, modulation.unbind(1)):
                base=layer_diag['base_gate']; gate=layer_diag['gate']
                pre.append(float(torch.mean(torch.abs(mod)/(torch.abs(base)+1e-8)).cpu()))
                act.append(float(torch.mean(torch.abs(torch.nn.functional.silu(gate)-torch.nn.functional.silu(base))).cpu()))
            out['R_pre'] = pre
            out['R_act'] = act
        else:
            out.update({'R_pre':'N/A','R_act':'N/A'})
    return out
