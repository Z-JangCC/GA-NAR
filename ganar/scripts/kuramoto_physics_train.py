from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,torch
from ..data import load_dataset,load_geometry_targets
from ..systems import Kuramoto64
from ..models import GeometryAdaptiveNonlinearRepresentation
from ..training import initialize_registered,cast_evaluation_model_fp64
from ..training.losses import prediction_loss,intensity_loss,allocation_loss
from ..protocol.rng import seed_everything,scientific_rng
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--weight',type=float,default=.01);p.add_argument('--epochs',type=int,default=400);a=p.parse_args(); b=load_dataset('kuramoto64');tr,va,te=b.split['train'],b.split['val'],b.split['test'];xtr=b.x[tr];xv=b.x[va];xt=b.x[te];ytr=b.y[tr];yv=b.y[va];xg,rho,pi,_=load_geometry_targets('kuramoto64');meta=json.loads(Path('data_store/geometry/kuramoto64/geometry.json').read_text());P=np.asarray(meta['projector']);model=initialize_registered(GeometryAdaptiveNonlinearRepresentation(63,63,P));device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model.to(device).float();opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-5);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=1e-5);X=torch.tensor(xtr,dtype=torch.float32,device=device);Y=torch.tensor(ytr,dtype=torch.float32,device=device);Xv=torch.tensor(xv,dtype=torch.float32,device=device);Yv=torch.tensor(yv,dtype=torch.float32,device=device);Xg=torch.tensor(xg,dtype=torch.float32,device=device);R=torch.tensor(rho,dtype=torch.float32,device=device);Pi=torch.tensor(pi,dtype=torch.float32,device=device);qmu=torch.tensor(b.q_stats.mean,dtype=torch.float32,device=device);qsd=torch.tensor(b.q_stats.scale,dtype=torch.float32,device=device);zmu=torch.tensor(b.z_stats.mean,dtype=torch.float32,device=device);zsd=torch.tensor(b.z_stats.scale,dtype=torch.float32,device=device);A=torch.tensor(Kuramoto64().A,dtype=torch.float32,device=device)
 def phys(y,x):
  th=torch.cat([y*zsd+zmu,torch.zeros(y.shape[0],1,device=device)],1);om=x*qsd+qmu;om=torch.cat([om,-om.sum(1,keepdim=True)],1);return torch.mean((om[:,:63]-torch.sum(A[:63]*(torch.sin(th[:,:63,None]-th[:,None,:])),2))**2)
 best=1e9;state=None;hist=[]
 for ep in range(a.epochs):
  rng=scientific_rng('kuramoto_physics',f'{a.seed}|{ep}');order=rng.permutation(len(X));go=rng.permutation(len(Xg));running=0
  for st in range(0,len(X),256):
   ids=order[st:st+256];gids=go[st:st+256];xb=X[torch.tensor(ids,device=device)];yb=Y[torch.tensor(ids,device=device)];xgb=Xg[torch.tensor(gids,device=device)];opt.zero_grad();o=model(xb,return_aux=True);og=model(xgb,return_aux=True);loss=prediction_loss(o[0],yb)+a.weight*phys(o[0],xb)+intensity_loss(og[1],R[torch.tensor(gids,device=device)])+allocation_loss(og[2],Pi[torch.tensor(gids,device=device)]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();running+=float(loss.detach())
  sched.step(); model.eval()
  with torch.no_grad(): vl=float(torch.mean((model(Xv)-Yv)**2))
  hist.append({'epoch':ep,'val':vl,'train':running/max(1,(len(X)+255)//256)});
  if vl<best:best=vl;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  if ep-(next((i for i,h in reversed(list(enumerate(hist))) if h['val']==best),ep))>=50: break
  model.train()
 model.load_state_dict(state); model=cast_evaluation_model_fp64(model); model.to(device); model.eval(); teX=torch.tensor(xt,dtype=torch.float64,device=device); teY=torch.tensor(b.y[te],dtype=torch.float64,device=device)
 with torch.no_grad(): mse=float(torch.mean((model(teX)-teY)**2))
 out=Path('optimization_outputs/system_final/kuramoto64/O14/ganar_physics')/str(a.seed);out.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),out/'checkpoint.pt');(out/'metrics.json').write_text(json.dumps({'system':'kuramoto64','model':'GA-NAR-Physics','seed':a.seed,'physics_weight':a.weight,'mse_std':mse,'best_val':best,'history':hist},indent=2));print(mse,best)
if __name__=='__main__':main()
