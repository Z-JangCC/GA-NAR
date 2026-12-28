"""Train-center-only recovery audit for local response descriptors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from ganar_lw_independent.local_physics_attribution import load_assets


def rmse(a,b):
    return float(np.mean((a-b)**2)**.5)


def fit_one(features, targets, train_ids, val_ids):
    x=StandardScaler().fit_transform(features[train_ids])
    y=targets[train_ids]
    folds=KFold(n_splits=3,shuffle=True,random_state=113)
    dist=pairwise_distances(x,metric="sqeuclidean")
    gamma=1/max(float(np.median(dist[dist>0])),1e-8)
    candidates=[("ridge",alpha,None) for alpha in (0.1,1.,10.)]
    candidates += [("rbf",alpha,gamma*factor)
                   for alpha in (0.001,0.01,0.1,1.)
                   for factor in (0.25,1.,4.)]
    cv=[]
    for kind,alpha,g in candidates:
        errors=[]
        for fit_ids,check_ids in folds.split(x):
            model=Ridge(alpha=alpha) if kind=="ridge" else KernelRidge(
                alpha=alpha,kernel="rbf",gamma=g)
            model.fit(x[fit_ids],y[fit_ids])
            errors.append(rmse(model.predict(x[check_ids]),y[check_ids]))
        cv.append(float(np.mean(errors)))
    best=int(np.argmin(cv))
    kind,alpha,g=candidates[best]
    model=Ridge(alpha=alpha) if kind=="ridge" else KernelRidge(
        alpha=alpha,kernel="rbf",gamma=g)
    model.fit(x,y)
    transform=StandardScaler().fit(features[train_ids])
    xval=transform.transform(features[val_ids])
    return {"kind":kind,"alpha":alpha,"gamma":g,
            "inner_cv_rmse":cv[best],
            "heldout_rmse":rmse(model.predict(xval),targets[val_ids])}


def audit(system, activation, target_bank=None):
    data,raw,xg,rho,pi,projector,train_ids,val_ids,anchor,_checkpoint,_bank=load_assets(
        system,activation,0,target_bank)
    torch.set_num_threads(1)
    with torch.no_grad():
        state=anchor.eval()(torch.as_tensor(xg,dtype=torch.float32)).numpy()
    features={"input":xg,"projected_input":xg@projector.T,
              "anchor_state":state,"input_plus_anchor_state":np.c_[xg,state]}
    if system=="kuramoto64":
        graph=nx.watts_strogatz_graph(64,6,.2,seed=0)
        adjacency=nx.to_numpy_array(graph)
        left,right=np.where(np.triu(adjacency,1)>0)
        phase=np.c_[state*raw["z_scale"]+raw["z_mean"],np.zeros(len(state))]
        edge=np.cos(phase[:,left]-phase[:,right])
        features["input_plus_predicted_edge_cosine"]=np.c_[xg,edge]
    targets={"rho":rho,"pi_dominant":pi[:,0]}
    result={"system":system,"activation":activation,
            "target_bank":str(target_bank) if target_bank else None,
            "train_centers":len(train_ids),
            "heldout_centers":len(val_ids),"targets":{},"features":{}}
    for name,values in targets.items():
        mean=float(values[train_ids].mean())
        baseline=rmse(np.full_like(values[val_ids],mean),values[val_ids])
        result["targets"][name]={"mean":mean,"train_sd":float(values[train_ids].std()),
                                 "constant_heldout_rmse":baseline}
    for name,values in features.items():
        result["features"][name]={}
        for target_name,target in targets.items():
            result["features"][name][target_name]=fit_one(
                values,target,train_ids,val_ids)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--system",choices=("ieee118_acpf","kuramoto64",
                                       "nonlinear_heat_fem"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--activation",default="relu")
    p.add_argument("--target-bank",type=Path,default=None)
    args=p.parse_args()
    result=audit(args.system,args.activation,args.target_bank)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(args.system,{key:{name:row[key]["heldout_rmse"]
                             for name,row in result["features"].items()}
                       for key in result["targets"]})


if __name__=="__main__":main()
