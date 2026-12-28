from __future__ import annotations
import torch
from torch import nn
from .backbone import SwiGLUBackbone
class ParameterMatchedSwiGLU(nn.Module):
    def __init__(self,d,m,width=128): super().__init__(); self.inp=nn.Linear(d,128); self.backbone=SwiGLUBackbone(128,width,4); self.out=nn.Linear(128,m)
    def forward(self,x): return self.out(self.backbone(self.inp(x)))
class ParameterMatchedReLU(nn.Module):
    def __init__(self,d,m,width=128):
        super().__init__(); self.inp=nn.Linear(d,128); self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(128,width),nn.ReLU(),nn.Linear(width,128)) for _ in range(4)]); self.out=nn.Linear(128,m)
    def forward(self,x):
        h=self.inp(x)
        for b in self.blocks:h=h+b(h)
        return self.out(h)
class GANRPred(ParameterMatchedSwiGLU): pass
def parameter_count_ga_nar(d,m): return 144*d+129*m+401287
def parameter_count_pm_swiglu(d,m,r): return 128*d+129*m+1544*r+640
def parameter_count_pm_relu(d,m,r): return 128*d+129*m+1028*r+640
def matched_width(d,m,kind="swiglu"):
    target=parameter_count_ga_nar(d,m); f=parameter_count_pm_swiglu if kind=="swiglu" else parameter_count_pm_relu; return min(range(1,2049),key=lambda r:(abs(f(d,m,r)-target),r))
