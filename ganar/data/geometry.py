from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import json
from pathlib import Path
from ..protocol.rng import scientific_rng
@dataclass
class GeometryBanks:
    directions: np.ndarray
    hutchinson: np.ndarray
    dominant_latent: np.ndarray
    complement_latent: np.ndarray
def build_geometry_banks(n,d,namespace="geometry"):
    rng=scientific_rng("sphere_direction",namespace); g=rng.normal(size=(n,8,d)); directions=g/np.linalg.norm(g,axis=-1,keepdims=True)
    h=scientific_rng("hutchinson",namespace).choice([-1.,1.],size=(n,8,d))
    rd=scientific_rng("dominant_subspace_latent",namespace).normal(size=(n,4,d)); rc=scientific_rng("complement_latent",namespace).normal(size=(n,4,d))
    return GeometryBanks(directions,h,rd,rc)

def load_geometry_targets(system, data_root="data_store/processed", geometry_root="data_store/geometry"):
    from .dataset import load_dataset
    bundle=load_dataset(system,data_root); g=np.load(Path(geometry_root)/system/"geometry.npz"); meta=json.loads((Path(geometry_root)/system/"geometry.json").read_text()); qg=g["centers"]; idx=[]
    for row in qg:
        dist=np.max(np.abs(bundle.q-row),axis=1); idx.append(int(np.argmin(dist)))
    rho=np.asarray(meta.get("rho",[]),float); pi=np.asarray(meta.get("allocation",[]),float); return bundle.x[np.asarray(idx)],rho,pi,np.asarray(idx)
