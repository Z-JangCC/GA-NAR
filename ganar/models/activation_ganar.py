from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from ..ganr import SubspaceBranch, orthogonal_embeddings, AllocationHead, auxiliary_injection


def _act(name):
    if name == "relu": return F.relu
    if name == "gelu": return F.gelu
    if name == "silu": return F.silu
    if name == "swiglu": return F.silu
    raise ValueError(name)


class ActivationBlock(nn.Module):
    def __init__(self, hidden=128, width=256, activation="relu"):
        super().__init__(); self.activation = activation
        self.a = nn.Linear(hidden, width)
        self.b = nn.Linear(width, hidden) if activation != "swiglu" else nn.Linear(hidden, width)
        self.c = nn.Linear(width, hidden) if activation == "swiglu" else None

    def forward(self, x):
        if self.activation == "swiglu":
            return x + self.c(F.silu(self.a(x)) * self.b(x))
        return x + self.b(_act(self.activation)(self.a(x)))


class ActivationBaseline(nn.Module):
    def __init__(self, d, m, activation="relu", hidden=128, width=256, blocks=4):
        super().__init__(); self.activation = activation
        self.stem = nn.Linear(d, hidden)
        self.blocks = nn.ModuleList([ActivationBlock(hidden, width, activation) for _ in range(blocks)])
        self.out = nn.Linear(hidden, m)

    def forward(self, x):
        h = self.stem(x)
        for block in self.blocks: h = block(h)
        return self.out(h)


class ActivationGANRLW(nn.Module):
    """Layer-wise GA-NAR paired with a selectable activation baseline."""
    def __init__(self, d, m, projector, activation="relu", hidden=128, width=256, blocks=4):
        super().__init__(); self.d=d; self.m=m; self.activation=activation; self.blocks_n=blocks
        self.register_buffer("P", torch.as_tensor(projector, dtype=torch.float32))
        self.stem = nn.Linear(d, hidden)
        self.br = SubspaceBranch(d); self.bc = SubspaceBranch(d)
        self.head = AllocationHead(hidden, 32, blocks, include_beta=True)
        # Each SubspaceBranch emits one constant plus 63 learned coordinates;
        # the orthogonal concatenation therefore has width 128.
        self.rproj = nn.Linear(128, hidden); self.cproj = nn.Linear(128, hidden)
        self.geometry_scale = nn.Parameter(torch.tensor(0.0))
        self.blocks = nn.ModuleList([ActivationBlock(hidden, width, activation) for _ in range(blocks)])
        self.out = nn.Linear(hidden, m)

    def warm_start_from(self, baseline):
        self.stem.load_state_dict(baseline.stem.state_dict())
        self.blocks.load_state_dict(baseline.blocks.state_dict())
        self.out.load_state_dict(baseline.out.state_dict())
        # Preserve the pretrained baseline function at the start of paired
        # GA-NAR-LW fine-tuning. Geometry projections remain trainable, while
        # the scalar gate starts at zero so the initial function is identical.
        with torch.no_grad():
            self.geometry_scale.zero_()

    def forward(self, x, return_aux=False):
        P=self.P.to(device=x.device,dtype=x.dtype); xr=x@P.T; xc=x@(torch.eye(self.d,device=x.device,dtype=x.dtype)-P).T
        zr=self.br(xr); zc=self.bc(xc); er,ep=orthogonal_embeddings(zr,zc)
        h=self.stem(x); rho,pi,beta=self.head(h)
        rr=self.rproj(er); cc=self.cproj(ep)
        for i,block in enumerate(self.blocks):
            geom = rho[:,None]*(torch.sqrt(beta[:,i:i+1]*pi[:,0:1])*rr + torch.sqrt(beta[:,i:i+1]*pi[:,1:2])*cc)
            h = h + self.geometry_scale * geom
            h = block(h)
        y=self.out(h); return (y,rho,pi) if return_aux else y
