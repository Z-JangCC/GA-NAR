from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np, torch
from ..data import load_dataset, load_geometry_targets
from ..models import ActivationBaseline, ActivationGANRLW
from ..training import train_model, initialize_registered, cast_evaluation_model_fp64
from ..protocol.rng import seed_everything
from ..training.optimization import train_optimization_candidate

ACTIVATIONS = ("relu", "gelu", "silu", "swiglu")

def _inputs(system, b):
    tr,va,te=b.split['train'],b.split['val'],b.split['test']
    if system == 'ieee118_acpf':
        xtr,xv,xt=b.x[tr],b.x[va],b.x[te]; d=99
    else:
        from .final_feature_comparators import _feature_bundle
        nf,_,_,_,_= _feature_bundle(system,b)
        xtr=np.c_[b.x[tr],nf(b.q[tr])]; xv=np.c_[b.x[va],nf(b.q[va])]; xt=np.c_[b.x[te],nf(b.q[te])]; d=xtr.shape[1]
    qg,rho,pi,_=load_geometry_targets(system); raw=np.load(Path('data_store/geometry')/system/'geometry.npz')['centers']
    if system=='ieee118_acpf': xg=qg
    else:
        from .final_feature_comparators import _feature_bundle
        nf,_,_,_,_= _feature_bundle(system,b); xg=np.c_[qg,nf(raw)]
    meta=json.loads((Path('data_store/geometry')/system/'geometry.json').read_text()); P=np.asarray(meta['projector']);
    if system=='kuramoto64': Paug=np.zeros((d,d));Paug[:63,:63]=P;Paug[63:,63:]=P;P=Paug
    elif system=='nonlinear_heat_fem': Paug=np.zeros((d,d));Paug[:16,:16]=P;Paug[16:,16:]=np.eye(16);P=Paug
    return (xtr,xv,xt,xg,rho,pi,b.y[tr],b.y[va],b.y[te],P)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--system',required=True,choices=['ieee118_acpf','kuramoto64','nonlinear_heat_fem']);ap.add_argument('--activation',required=True,choices=ACTIVATIONS);ap.add_argument('--method',required=True,choices=['baseline','ga_nar_lw']);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--candidate',default='O03');ap.add_argument('--epochs',type=int,default=400);ap.add_argument('--validation-only',action='store_true');ap.add_argument('--baseline-checkpoint');ap.add_argument('--output-root',default='optimization_outputs/paired_activation');a=ap.parse_args()
    b=load_dataset(a.system); xtr,xv,xt,xg,rho,pi,ytr,yv,yt,P=_inputs(a.system,b); d=xtr.shape[1];m=ytr.shape[1]
    base=initialize_registered(ActivationBaseline(d,m,a.activation)); st=None
    if a.method=='baseline' or not a.baseline_checkpoint:
        st=train_model(base,xtr,ytr,xv,yv,epochs=a.epochs,seed=a.seed,x_geometry=xg)
    if a.baseline_checkpoint:
        base.load_state_dict(torch.load(a.baseline_checkpoint,map_location='cpu',weights_only=True))
    if a.method=='baseline': model=base; train=st
    else:
        seed_everything(a.seed); model=initialize_registered(ActivationGANRLW(d,m,P,a.activation)); model.warm_start_from(base)
        model,train=train_optimization_candidate(model,a.candidate,xtr,ytr,xv,yv,xg,rho,pi,seed=a.seed,epochs=a.epochs,use_int=True,use_alloc=True,initialize_model=False)
    model=cast_evaluation_model_fp64(model);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model.to(dev).eval()
    val_mse=float(train['best_val'])
    row={'system':a.system,'activation':a.activation,'method':a.method,'seed':a.seed,'candidate':a.candidate,'best_val':val_mse,'feature_hash':hashlib.sha256(np.ascontiguousarray(xtr).tobytes()).hexdigest(),'protocol':'ganar-paired-activation-v3','validation_only':bool(a.validation_only),'train':train}
    if not a.validation_only:
        with torch.no_grad(): pred=model(torch.tensor(xt,dtype=torch.float64,device=dev)).cpu().numpy()
        row['mse_std']=float(np.mean((pred-yt)**2))
    tag='selection' if a.validation_only else 'final'
    out=Path(a.output_root)/tag/a.system/a.activation/a.method/a.candidate/str(a.seed);out.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),out/'checkpoint.pt');(out/'metrics.json').write_text(json.dumps(row,indent=2,default=str));print(json.dumps({k:v for k,v in row.items() if k!='train'},indent=2))
if __name__=='__main__':main()
