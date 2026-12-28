from __future__ import annotations
import torch
from torch import nn
from ..ganr import SubspaceBranch,orthogonal_embeddings,AllocationHead,auxiliary_injection
from .backbone import SwiGLUBackbone
from .baselines import matched_width

class ResidualGeometryAdaptiveNAR(nn.Module):
    """GA-NAR residual adapter: a stable prediction path plus geometry residual."""
    def __init__(self,d,m,projector):
        super().__init__(); self.register_buffer('P',torch.as_tensor(projector,dtype=torch.float32)); self.d=d; self.m=m
        self.base_stem=nn.Linear(d,128); self.base_backbone=SwiGLUBackbone(ff=matched_width(d,m,'swiglu')); self.base_out=nn.Linear(128,m)
        self.br=SubspaceBranch(d); self.bc=SubspaceBranch(d); self.stem=nn.Linear(d,128); self.head=AllocationHead(); self.backbone=SwiGLUBackbone(); self.delta_out=nn.Linear(128,m); self.residual_adapter=True
        nn.init.zeros_(self.delta_out.weight); nn.init.zeros_(self.delta_out.bias)
    def zero_residual(self):
        nn.init.zeros_(self.delta_out.weight); nn.init.zeros_(self.delta_out.bias)
    def forward(self,x,return_aux=False):
        P=self.P.to(x); xr=x@P.T; xc=x@(torch.eye(self.d,device=x.device)-P).T; zr=self.br(xr); zc=self.bc(xc); er,ep=orthogonal_embeddings(zr,zc); h0=self.stem(x); rho,pi,_=self.head(h0); h_geom=self.backbone(h0+auxiliary_injection(rho,pi,er,ep)); base=self.base_out(self.base_backbone(self.base_stem(x))); y=base+self.delta_out(h_geom)
        return (y,rho,pi) if return_aux else y
