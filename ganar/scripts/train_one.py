from __future__ import annotations
import argparse,json,os,time
from pathlib import Path
import numpy as np,torch
from ..data import load_dataset,load_geometry_targets
from ..controls import build_random_projector
from ..models import (ParameterMatchedReLU,ParameterMatchedSwiGLU,
                      GeometryAdaptiveNonlinearRepresentation, GANRPred, GANRInt,
                      GANRAlloc, GANRUniformDepth, GANRPreBackbone,
                      FourierNeuralOperatorBaseline)
from ..models.baselines import matched_width
from ..training import train_model,cast_evaluation_model_fp64,initialize_registered
from ..training.optimization import train_optimization_candidate
from ..protocol.rng import seed_everything
from ..evaluation.formal import evaluate_formal_model

def make_model(system,name,d,m,geometry,q_mean=None,q_scale=None):
    if name=='pm_relu': return ParameterMatchedReLU(d,m,matched_width(d,m,'relu'))
    if name=='pm_swiglu': return ParameterMatchedSwiGLU(d,m,matched_width(d,m,'swiglu'))
    if name in ('ganr_pred','ganr_int','ganr_alloc','ganar','ganar_uniformdepth','ganar_prebackbone'):
        classes={'ganr_pred':GANRPred,'ganr_int':GANRInt,'ganr_alloc':GANRAlloc,
                 'ganar':GeometryAdaptiveNonlinearRepresentation,
                 'ganar_uniformdepth':GANRUniformDepth,
                 'ganar_prebackbone':GANRPreBackbone}
        return classes[name](d,m,geometry)
    if name=='ganar_randproj':
        R=int(round(np.trace(geometry))); return GeometryAdaptiveNonlinearRepresentation(d,m,build_random_projector(d,R,'p1_object_100'),supervise_int=True,supervise_alloc=True)
    if name=='fno': return FourierNeuralOperatorBaseline(d,m,q_mean=q_mean,q_scale=q_scale)
    raise KeyError(name)

def train_one(system,model_name,seed,epochs=400):
    bundle=load_dataset(system); xtr,ytr,_,_=bundle.split_arrays('train'); xv,yv,_,_=bundle.split_arrays('val'); xt,yt,_,_=bundle.split_arrays('test'); d,m=xtr.shape[1],ytr.shape[1]
    if system=='quartic': raise ValueError('Q0 has no neural runs')
    seed_everything(seed); meta=json.loads((Path('data_store/geometry')/system/'geometry.json').read_text()); P=np.asarray(meta['projector']); model=make_model(system,model_name,d,m,P,bundle.q_stats.mean,bundle.q_stats.scale); xg,rho,pi,_=load_geometry_targets(system)
    if model_name=='ganar_randproj' and system=='ieee118_acpf':
        rp=np.load('data_store/geometry/ieee118_acpf/random_allocation.npz'); pi=rp['allocation']
    use_rho=model_name in ('ganr_int','ganar','ganar_randproj','ganar_uniformdepth','ganar_prebackbone'); use_pi=model_name in ('ganr_alloc','ganar','ganar_randproj','ganar_uniformdepth','ganar_prebackbone')
    geometry_models={'ganr_pred','ganr_int','ganr_alloc','ganar','ganar_randproj','ganar_uniformdepth','ganar_prebackbone'}
    if model_name in geometry_models:
        model,train=train_optimization_candidate(model,'O03',xtr,ytr,xv,yv,xg,
            rho if use_rho else np.zeros_like(rho), pi if use_pi else np.full_like(pi,0.5),
            seed=seed,epochs=epochs,use_int=use_rho,use_alloc=use_pi)
    else:
        model=initialize_registered(model)
        # Use the same registered minibatch-order namespace as geometry models
        # so architectural comparisons do not inherit a seed/order confounder.
        train=train_model(model,xtr,ytr,xv,yv,epochs=epochs,seed=seed,x_geometry=xg,
                          order_namespace='optimization_minibatch')
    model=cast_evaluation_model_fp64(model); eval_start=time.time(); metrics=evaluate_formal_model(system,model,seed); metrics.update({'model':model_name,'train':train,'evaluation_wall_time':time.time()-eval_start,'protocol':'ganar-optimized-final-v1','candidate':'O03','status':'completed','checkpoint_epoch':train['best_epoch']});
    if model_name=='fno': metrics.update({'fno_parameter_count':model.real_scalar_parameter_count,'fno_modes':[8,8],'fno_width':64,'fno_depth':4,'fno_padding':4})
    if model_name=='ganar_randproj': metrics.update({'E_alloc':'N/A','E_alloc_status':'unresolved_without_random_probe_target'})
    out=Path('outputs')/system/model_name/str(seed);out.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':model.state_dict(),'system':system,'model':model_name,'seed':seed},out/'checkpoint.pt');(out/'metrics.json').write_text(json.dumps(metrics,indent=2,default=str)); return metrics
def main():
    p=argparse.ArgumentParser();p.add_argument('--system',required=True);p.add_argument('--model',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--epochs',type=int,default=400);a=p.parse_args(); print(json.dumps(train_one(a.system,a.model,a.seed,a.epochs),indent=2,default=str))
if __name__=='__main__':main()
