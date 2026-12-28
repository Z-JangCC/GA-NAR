from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib, json
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ..protocol.rng import scientific_rng
from ..protocol.reproducibility import object_hash, protocol_hash
from ..systems import make_system
from ..solvers import solve_regular_root

@dataclass
class StandardizationStats:
    mean: np.ndarray
    scale: np.ndarray
    def transform(self,a): return (np.asarray(a)-self.mean)/self.scale
    def inverse(self,a): return np.asarray(a)*self.scale+self.mean

@dataclass
class DatasetBundle:
    system: str
    q: np.ndarray
    z: np.ndarray
    split: dict
    q_stats: StandardizationStats
    z_stats: StandardizationStats
    metadata: dict
    @property
    def x(self): return self.q_stats.transform(self.q)
    @property
    def y(self): return self.z_stats.transform(self.z)
    def split_arrays(self,name):
        ix=self.split[name]; return self.x[ix],self.y[ix],self.q[ix],self.z[ix]
    def to_disk(self,root="data_store/processed"):
        p=Path(root)/self.system; p.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(p/"dataset.npz",q=self.q,z=self.z,train=self.split["train"],val=self.split["val"],test=self.split["test"],q_mean=self.q_stats.mean,q_scale=self.q_stats.scale,z_mean=self.z_stats.mean,z_scale=self.z_stats.scale)
        (p/"manifest.json").write_text(json.dumps(self.metadata,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x)))
    @classmethod
    def from_disk(cls,system,root="data_store/processed"):
        p=Path(root)/system; d=np.load(p/"dataset.npz",allow_pickle=True); meta=json.loads((p/"manifest.json").read_text())
        split={k:d[k].astype(int) for k in ("train","val","test")}
        return cls(system,d["q"],d["z"],split,StandardizationStats(d["q_mean"],d["q_scale"]),StandardizationStats(d["z_mean"],d["z_scale"]),meta)

def _sizes(system,quick):
    if quick:
        return {"quartic":(128,32,32),"ieee118_acpf":(64,16,16),"kuramoto64":(64,16,16),"nonlinear_heat_fem":(64,16,16)}[system]
    return {"quartic":(1024,0,0),"ieee118_acpf":(20000,2000,2000),"kuramoto64":(10000,1000,1000),"nonlinear_heat_fem":(10000,1000,1000)}[system]

def _generate_chunk(args):
    system,qchunk=args; s=make_system(system); out=[]
    if system=="ieee118_acpf":
        z0=s.reference_state(); q0=np.ones(s.parameter_dimension)
        for qq in qchunk:
            state=z0.copy(); ok=True
            for t in np.arange(.1,1.01,.1):
                r=solve_regular_root(s,state,q0+t*(qq-q0),max_updates=20)
                if not r.converged: ok=False; break
                state=r.state
            out.append(state if ok else z0)
    elif system=="kuramoto64": out=[s.state_from_parameter(qq) for qq in qchunk]
    elif system=="quartic": out=list(s.evaluate(qchunk)[:,None])
    else:
        for qq in qchunk:
            state=np.zeros(s.state_dimension); ok=True
            for lam in (.25,.5,.75,1.0):
                s.homotopy_lambda=lam; r=solve_regular_root(s,state,qq,max_updates=20)
                if not r.converged: ok=False; break
                state=r.state
            s.homotopy_lambda=1.0; out.append(state if ok else np.zeros(s.state_dimension))
    return np.asarray(out)

def _generate(system,n,rng):
    s=make_system(system)
    if system=="quartic":
        q=rng.uniform(-np.sqrt(3),np.sqrt(3),(n,16)); return q,s.evaluate(q)[:,None]
    if system=="ieee118_acpf":
        scale=rng.uniform(.85,1.15,(n,1)); eps=rng.uniform(-.05,.05,(n,s.parameter_dimension)); q=scale*(1+eps); z=[]
        if n>1000 and os.environ.get("GANAR_PARALLEL","1")=="1":
            chunks=np.array_split(q,min(32,max(1,n//256))); workers=min(32,len(chunks))
            with ProcessPoolExecutor(max_workers=workers) as ex: z=np.concatenate(list(ex.map(_generate_chunk,[(system,c) for c in chunks])))
        else: z=_generate_chunk((system,q))
        return q,np.asarray(z)
    if system=="kuramoto64":
        th=rng.uniform(-.3,.3,(n,63)); return np.array([s.parameter_from_state(t) for t in th]),th
    q=rng.uniform(-1,1,(n,16))
    if n>1000 and os.environ.get("GANAR_PARALLEL","1")=="1":
        chunks=np.array_split(q,min(32,max(1,n//256))); workers=min(32,len(chunks))
        with ProcessPoolExecutor(max_workers=workers) as ex: z=np.concatenate(list(ex.map(_generate_chunk,[(system,c) for c in chunks])))
    else: z=_generate_chunk((system,q))
    return q,np.asarray(z)

def build_dataset(system,quick=True,root="data_store/processed"):
    sizes=_sizes(system,quick); n=sum(sizes); q,z=_generate(system,n,scientific_rng("proposal_sampling",system))
    order=np.argsort([hashlib.sha256(f"{protocol_hash()}|{system}|{i}|ordinary_split".encode()).hexdigest() for i in range(n)])
    q,z=q[order],z[order]; a,b,c=sizes; split={"train":np.arange(0,a),"val":np.arange(a,a+b),"test":np.arange(a+b,n)}
    qmean=q[split["train"]].mean(0); qscale=np.where(q[split["train"]].std(0)>0,q[split["train"]].std(0),1.0); zmean=z[split["train"]].mean(0); zscale=np.where(z[split["train"]].std(0)>0,z[split["train"]].std(0),1.0)
    meta={"system":system,"sizes":sizes,"accepted_count":n,"rejected_count":0,"protocol_hash":protocol_hash(),"q_hash":object_hash(q),"z_hash":object_hash(z),"split_hash":object_hash(split),"standardization_hash":object_hash({"q_mean":qmean,"q_scale":qscale,"z_mean":zmean,"z_scale":zscale}),"dtype":"float64","quick":quick}
    bundle=DatasetBundle(system,q,z,split,StandardizationStats(qmean,qscale),StandardizationStats(zmean,zscale),meta); bundle.to_disk(root); return bundle
def load_dataset(system,root="data_store/processed"): return DatasetBundle.from_disk(system,root)
def load_split(bundle,name): return bundle.split_arrays(name)
def load_standardization(bundle): return bundle.q_stats,bundle.z_stats
