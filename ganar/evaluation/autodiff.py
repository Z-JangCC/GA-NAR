from __future__ import annotations
import torch
def verify_autodiff_jvp(seed=20260922,tol=1e-12):
    torch.manual_seed(seed); dtype=torch.float64; d=4; m=3; A=torch.randn(m,d,d,dtype=dtype); A=(A+A.transpose(-1,-2))/2; x=torch.randn(d,dtype=dtype); n=torch.randn(d,dtype=dtype); n=n/n.norm(); V=torch.randint(0,2,(8,d),dtype=dtype)*2-1
    def g(u): return torch.stack([.5*u@A[k]@u for k in range(m)])
    exact=torch.stack([torch.stack([v@(A[k]@n) for k in range(m)]) for v in V]); vals=[]
    for v in V:
        _,jp=torch.func.jvp(g,(x+1e-3*n,),(v,)); _,jm=torch.func.jvp(g,(x-1e-3*n,),(v,)); vals.append((jp-jm)/(2e-3))
    got=torch.stack(vals); err=torch.max(torch.abs(got-exact)).item(); return bool(err<=tol),err
