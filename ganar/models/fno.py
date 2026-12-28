from __future__ import annotations
import torch
from torch import nn

class SpectralConv2d(nn.Module):
    def __init__(self,in_channels,out_channels,modes1=8,modes2=8):
        super().__init__(); self.in_channels=in_channels; self.out_channels=out_channels; self.modes1=modes1; self.modes2=modes2; scale=1/(in_channels*out_channels); self.weight1=nn.Parameter(scale*torch.randn(in_channels,out_channels,modes1,modes2,dtype=torch.cfloat)); self.weight2=nn.Parameter(scale*torch.randn(in_channels,out_channels,modes1,modes2,dtype=torch.cfloat))
    def compl_mul2d(self,x,w): return torch.einsum('bixy,ioxy->boxy',x,w.to(x.dtype))
    def forward(self,x):
        b,_,h,w=x.shape; x_ft=torch.fft.rfft2(x); out_ft=torch.zeros(b,self.out_channels,h,w//2+1,dtype=x_ft.dtype,device=x.device); out_ft[:,:,:self.modes1,:self.modes2]=self.compl_mul2d(x_ft[:,:,:self.modes1,:self.modes2],self.weight1); out_ft[:,:,-self.modes1:,:self.modes2]=self.compl_mul2d(x_ft[:,:,-self.modes1:,:self.modes2],self.weight2); return torch.fft.irfft2(out_ft,s=(h,w))

class FourierNeuralOperatorBaseline(nn.Module):
    def __init__(self,d,m,width=64,q_mean=None,q_scale=None):
        super().__init__(); self.input_channels=3; self.width=width; self.depth=4; self.modes=(8,8); self.padding=4; self.output_dim=m; self.grid=25; self.q_dim=d; self.lift=nn.Conv2d(3,width,1); self.spectral=nn.ModuleList([SpectralConv2d(width,width,8,8) for _ in range(4)]); self.local=nn.ModuleList([nn.Conv2d(width,width,1) for _ in range(4)]); self.proj1=nn.Conv2d(width,128,1); self.proj2=nn.Conv2d(128,1,1)
        xy=torch.linspace(0,1,25); X,Y=torch.meshgrid(xy,xy,indexing='ij'); basis=torch.stack([torch.sin(a*torch.pi*X)*torch.sin(b*torch.pi*Y) for a in range(1,5) for b in range(1,5)],-1); self.register_buffer('basis',basis); self.register_buffer('q_mean',torch.zeros(d) if q_mean is None else torch.as_tensor(q_mean,dtype=torch.float32)); self.register_buffer('q_scale',torch.ones(d) if q_scale is None else torch.as_tensor(q_scale,dtype=torch.float32))
    @property
    def real_scalar_parameter_count(self): return sum(p.numel()*(2 if p.is_complex() else 1) for p in self.parameters())
    def forward(self,x):
        q=x*self.q_scale.to(x)+self.q_mean.to(x); source=10*(1+.05*torch.einsum('bq,xyq->bxy',q,self.basis.to(x))); B=x.shape[0]; xx=torch.linspace(0,1,25,device=x.device,dtype=x.dtype)[None,None,:,None].expand(B,1,25,25); yy=torch.linspace(0,1,25,device=x.device,dtype=x.dtype)[None,None,None,:].expand(B,1,25,25); h=torch.cat([source[:,None],xx,yy],1); h=self.lift(h); h=torch.nn.functional.pad(h,(0,self.padding,0,self.padding))
        for i,(spec,local) in enumerate(zip(self.spectral,self.local)):
            h=spec(h)+local(h); h=torch.nn.functional.gelu(h) if i<3 else h
        h=h[:,:,:25,:25]; h=torch.nn.functional.gelu(self.proj1(h)); field=self.proj2(h)[:,0,1:-1,1:-1]; return field.reshape(B,-1)
