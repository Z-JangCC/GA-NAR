from __future__ import annotations
import torch
from torch import nn
class SubspaceBranch(nn.Module):
    def __init__(self,d,branch_width=8):
        super().__init__(); self.project=nn.Linear(d,branch_width); self.out=nn.Linear(branch_width,63,bias=False)
    def forward(self,x): return torch.cat([torch.ones(x.shape[0],1,device=x.device,dtype=x.dtype),self.out(torch.nn.functional.silu(self.project(x)))],1)
