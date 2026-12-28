from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np,torch
from scipy.sparse.linalg import splu
from ..data import load_dataset
from ..systems import Kuramoto64,NonlinearHeatFEM
from ..models import ParameterMatchedSwiGLU
from ..models.baselines import matched_width
from ..training import train_model,initialize_registered,cast_evaluation_model_fp64
def build_features(system,b):
    if system=='kuramoto64':
        s=Kuramoto64(); feat=lambda q: np.asarray([s.linear_response_feature(v) for v in q]); tr=b.split['train']; ftr=feat(b.q[tr]);mu=ftr.mean(0);sd=np.where(ftr.std(0)>0,ftr.std(0),1.)
        return feat,mu,sd,'graph_laplacian_inverse'
    s=NonlinearHeatFEM(); K=s.jacobian_state(np.zeros(529),np.zeros(16)).tocsc(); lu=splu(K); Jq=s.jacobian_parameter(np.zeros(529),np.zeros(16)); base=-s.residual(np.zeros(529),np.zeros(16)); feat=lambda q: lu.solve((base[:,None]-Jq@np.asarray(q).T)).T; tr=b.split['train'];ftr=feat(b.q[tr]);mu=ftr.mean(0);sd=np.where(ftr.std(0)>0,ftr.std(0),1.)
    _,_,Vt=np.linalg.svd(ftr-mu,full_matrices=False);U=Vt[:16];old=feat;old_mu=mu.copy();feat=lambda q: (old(q)-old_mu)@U.T;mu=np.zeros(16);sd=np.where(feat(b.q[tr]).std(0)>0,feat(b.q[tr]).std(0),1.);return feat,mu,sd,'rank16_fem_linear_response'
def main():
    p=argparse.ArgumentParser();p.add_argument('--system',choices=['kuramoto64','nonlinear_heat_fem'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--match-residual',action='store_true');a=p.parse_args();b=load_dataset(a.system);feat,mu,sd,feature_kind=build_features(a.system,b);tr,va,te=b.split['train'],b.split['val'],b.split['test'];ftr=feat(b.q[tr]);fva=feat(b.q[va]);fte=feat(b.q[te]);xtr=np.c_[b.x[tr],(ftr-mu)/sd];xv=np.c_[b.x[va],(fva-mu)/sd];xt=np.c_[b.x[te],(fte-mu)/sd];target=855305 if a.system=='kuramoto64' else 948421;width=min(range(1,1000),key=lambda r:abs((128*xtr.shape[1]+129*b.z.shape[1]+1544*r+640)-target)) if a.match_residual else matched_width(xtr.shape[1],b.z.shape[1],'swiglu');m=initialize_registered(ParameterMatchedSwiGLU(xtr.shape[1],b.z.shape[1],width));st=train_model(m,xtr,b.y[tr],xv,b.y[va],epochs=400,seed=a.seed,x_geometry=xtr[:min(len(xtr),1024)],batch_size=256);m=cast_evaluation_model_fp64(m);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');m.to(dev).eval();
    with torch.no_grad():pred=m(torch.tensor(xt,dtype=torch.float64,device=dev)).cpu().numpy()
    row={'system':a.system,'model':'PM-SwiGLU-FeatureMatched-CapacityMatched' if a.match_residual else 'PM-SwiGLU-FeatureMatched','seed':a.seed,'feature_kind':feature_kind,'feature_dim':int(ftr.shape[1]),'feature_hash':hashlib.sha256(np.ascontiguousarray(ftr).tobytes()).hexdigest(),'mse_std':float(np.mean((pred-b.y[te])**2)),'best_val':st['best_val'],'train':st,'parameter_count':sum(p.numel() for p in m.parameters())};tag='pm_feature_capacity_matched' if a.match_residual else 'pm_feature_matched';out=Path('optimization_outputs/fairness')/a.system/tag/str(a.seed);out.mkdir(parents=True,exist_ok=True);torch.save(m.state_dict(),out/'checkpoint.pt');(out/'metrics.json').write_text(json.dumps(row,indent=2,default=str));print(json.dumps(row,indent=2,default=str))
if __name__=='__main__':main()
