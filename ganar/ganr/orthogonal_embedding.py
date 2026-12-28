from __future__ import annotations
import torch
def orthogonal_embeddings(zr,zc):
    h=zr.shape[1]+zc.shape[1]
    er=torch.zeros(zr.shape[0],h,device=zr.device,dtype=zr.dtype)
    ep=er.clone()
    scale=h**0.5
    er[:,:zr.shape[1]]=scale*zr/(zr.norm(dim=1,keepdim=True)+1e-12)
    ep[:,zr.shape[1]:]=scale*zc/(zc.norm(dim=1,keepdim=True)+1e-12)
    return er,ep
