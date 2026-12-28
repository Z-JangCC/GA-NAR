from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,torch
from ..data import load_dataset,load_geometry_targets
from ..models import GeometryAdaptiveNonlinearRepresentation,ResidualGeometryAdaptiveNAR,ParameterMatchedSwiGLU,ParameterMatchedReLU
from ..models.baselines import matched_width
from ..training import train_model,initialize_registered,cast_evaluation_model_fp64
from ..training.optimization import train_optimization_candidate
from ..training.optimization import candidate_spec
from ..evaluation.formal import evaluate_formal_model
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['ganar','ganar_residual','ganar_randproj','ganr_pred','ganr_int','ganr_alloc','pm_swiglu','pm_relu'],required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--system',default='ieee118_acpf'); p.add_argument('--candidate',default='O03'); p.add_argument('--epochs',type=int,default=400); a=p.parse_args()
    b=load_dataset(a.system); xtr,ytr,_,_=b.split_arrays('train'); xv,yv,_,_=b.split_arrays('val'); xg,rho,pi,_=load_geometry_targets(a.system); meta=json.loads((Path('data_store/geometry')/a.system/'geometry.json').read_text()); P=np.asarray(meta['projector'])
    if a.model=='ganar_randproj':
        rp=np.load('data_store/geometry/ieee118_acpf/random_allocation.npz'); P=rp['projector']; pi=rp['allocation']
    if a.model in ('ganar','ganar_residual','ganar_randproj','ganr_pred','ganr_int','ganr_alloc'):
        cls=ResidualGeometryAdaptiveNAR if a.model=='ganar_residual' else GeometryAdaptiveNonlinearRepresentation; model=cls(xtr.shape[1],ytr.shape[1],P); model,train=train_optimization_candidate(model,a.candidate,xtr,ytr,xv,yv,xg,rho,pi,seed=a.seed,epochs=a.epochs,use_int=a.model in ('ganar','ganar_residual','ganar_randproj','ganr_int'),use_alloc=a.model in ('ganar','ganar_residual','ganar_randproj','ganr_alloc'))
    elif a.model=='pm_relu':
        model=initialize_registered(ParameterMatchedReLU(xtr.shape[1],ytr.shape[1],matched_width(xtr.shape[1],ytr.shape[1],'relu'))); train=train_model(model,xtr,ytr,xv,yv,epochs=a.epochs,seed=a.seed,x_geometry=xg,batch_size=256)
    else:
        model=initialize_registered(ParameterMatchedSwiGLU(xtr.shape[1],ytr.shape[1])); spec=candidate_spec(a.candidate); train=train_model(model,xtr,ytr,xv,yv,epochs=a.epochs,seed=a.seed,x_geometry=xg,batch_size=256,lr=spec.get('lr_max',1e-3))
    model=cast_evaluation_model_fp64(model); metrics=evaluate_formal_model(a.system,model,a.seed); metrics.update({'model':a.model,'candidate':a.candidate,'train':train,'protocol':'ganar-system-specific-optimization-v1','status':'completed'}); out=Path('optimization_outputs/system_final')/a.system/a.candidate/a.model/str(a.seed); out.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),out/'checkpoint.pt'); (out/'metrics.json').write_text(json.dumps(metrics,indent=2,default=str)); print(json.dumps(metrics,indent=2,default=str))
if __name__=='__main__': main()
