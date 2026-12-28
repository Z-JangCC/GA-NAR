"""Centered local gate correction on a frozen mean-trained V99 GANR."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class CenteredV99Gate(nn.Module):
    def __init__(self, base, fit: dict, physical: bool,
                 scale: float, target_sd: np.ndarray,
                 rho_gain: float = 1.0, pi_gain: float = 1.0):
        super().__init__()
        self.base=base
        for parameter in base.parameters():parameter.requires_grad_(False)
        for key in ("basis","feature_mean","feature_scale","centers","target_mean"):
            self.register_buffer(key,torch.as_tensor(fit[key],dtype=torch.float32))
        self.register_buffer("dual",torch.as_tensor(
            fit["dual_physical"] if physical else np.zeros_like(fit["dual_physical"]),
            dtype=torch.float32))
        self.register_buffer("target_sd",torch.as_tensor(np.maximum(target_sd,1e-8),
                                                       dtype=torch.float32))
        self.gamma=float(fit["gamma"])
        self.absolute=bool(fit.get("absolute",False))
        self.scale=float(scale)
        self.rho_gain=float(rho_gain)
        self.pi_gain=float(pi_gain)
        self.static_gate=nn.Parameter(torch.zeros(4,256))
        self.rho_gate=nn.Parameter(torch.zeros(4,256))
        self.pi_gate=nn.Parameter(torch.zeros(4,256))
        self.last=None

    def descriptors(self,x):
        projected=x@self.basis.to(x)
        feature=(torch.cat((projected,projected.abs()),dim=-1)
                 if self.absolute else projected)
        feature=(feature-self.feature_mean.to(x))/self.feature_scale.to(x)
        kernel=torch.exp(-self.gamma*torch.cdist(feature,self.centers.to(x)).square())
        values=self.target_mean.to(x)+kernel@self.dual.to(x)
        rho=values[:,0].clamp(1e-6,1-1e-6)
        pi0=values[:,1].clamp(1e-6,1-1e-6)
        return rho,torch.stack((pi0,1-pi0),dim=-1)

    def forward(self,x,*,rho_override=None,pi_override=None,
                return_diagnostics=False):
        rho,pi=self.descriptors(x)
        if rho_override is not None:rho=rho_override.to(rho)
        if pi_override is not None:pi=pi_override.to(pi)
        means=self.target_mean.to(x)
        spread=self.target_sd.to(x)
        dr=self.rho_gain*(rho-means[0])/spread[0]
        dp=self.pi_gain*(pi[:,0]-means[1])/spread[1]
        projector=self.base.projector.to(x)
        dominant=self.base.dominant_encoder(x@projector.T)
        complement=self.base.complement_encoder(x-x@projector.T)
        shared=self.base.controller(torch.cat((x,dominant,complement),dim=-1))
        beta=torch.softmax(self.base.beta_head(shared)/self.base.beta_temperature,dim=-1)
        pi_mean=torch.stack((means[1],1-means[1]))
        effective_pi=torch.softmax(pi_mean.clamp_min(1e-12).log() /
                                   self.base.log_allocation_temperature.exp(),dim=-1)
        hidden=self.base.backbone.stem(x)
        ratios=[]
        for layer,block in enumerate(self.base.backbone.blocks):
            base_gate,value=block.base_terms(hidden)
            geometry=self.base.layer_geometry[layer]
            dominant_raw=geometry["dominant"](dominant)
            complement_raw=geometry["complement"](complement)
            dominant_unit=dominant_raw/dominant_raw.square().mean(dim=-1,keepdim=True).add(1e-12).sqrt()
            complement_unit=complement_raw/complement_raw.square().mean(dim=-1,keepdim=True).add(1e-12).sqrt()
            allocated=effective_pi[0].sqrt()*dominant_unit+effective_pi[1].sqrt()*complement_unit
            gate_rms=base_gate.square().mean(dim=-1,keepdim=True).add(1e-12).sqrt()
            layer_scale=(self.base.layer_scale[layer] if self.base.learnable_layer_scale
                         else x.new_tensor(1.0))
            base_modulation=(self.base.adapter_scale*layer_scale*means[0]*
                             beta[:,layer:layer+1].sqrt()*allocated*gate_rms)
            correction=gate_rms*(self.static_gate[layer]+self.scale*(
                dr[:,None]*self.rho_gate[layer]+dp[:,None]*self.pi_gate[layer]))
            hidden=block.update(hidden,base_gate+base_modulation+correction,value)
            if return_diagnostics:
                ratios.append((correction.square().mean().sqrt()/
                               base_gate.square().mean().sqrt().clamp_min(1e-12)))
        self.last={"rho":rho,"pi":pi,"dr":dr,"dp":dp,
                   "layer_ratios":torch.stack(ratios) if ratios else None}
        return self.base.backbone.output(hidden)
