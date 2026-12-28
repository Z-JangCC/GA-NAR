"""Four-layer residual-aligned gate using centered physical rho/pi only."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ganar_lw_independent.models.baselines import MatchedActivation


class CenteredPhysicalGate(nn.Module):
    def __init__(self, anchor: MatchedActivation, fit: dict, physical: bool,
                 scale: float, rho_gain: float, pi_gain: float,
                 target_sd: np.ndarray):
        super().__init__()
        self.anchor=anchor
        for parameter in anchor.parameters():
            parameter.requires_grad_(False)
        for key in ("basis","feature_mean","feature_scale","centers","target_mean"):
            self.register_buffer(key,torch.as_tensor(fit[key],dtype=torch.float32))
        self.register_buffer("dual",torch.as_tensor(
            fit["dual_physical"] if physical else np.zeros_like(fit["dual_physical"]),
            dtype=torch.float32))
        self.register_buffer("target_sd",torch.as_tensor(np.maximum(target_sd,1e-8),
                                                       dtype=torch.float32))
        self.absolute=bool(fit["absolute"])
        self.gamma=float(fit["gamma"])
        self.scale=float(scale)
        self.rho_gain=float(rho_gain)
        self.pi_gain=float(pi_gain)
        self.static_gate=nn.Parameter(torch.zeros(4,256))
        self.rho_gate=nn.Parameter(torch.zeros(4,256))
        self.pi_gate=nn.Parameter(torch.zeros(4,256))
        self.last=None

    def descriptors(self,x):
        projected=x@self.basis.to(x)
        features=(torch.cat((projected,projected.abs()),dim=-1)
                  if self.absolute else projected)
        features=(features-self.feature_mean.to(x))/self.feature_scale.to(x)
        kernel=torch.exp(-self.gamma*torch.cdist(features,self.centers.to(x)).square())
        values=self.target_mean.to(x)+kernel@self.dual.to(x)
        rho=values[:,0].clamp(1e-6,1-1e-6)
        pi0=values[:,1].clamp(1e-6,1-1e-6)
        return rho,torch.stack((pi0,1-pi0),dim=-1)

    def forward(self,x,*,rho_override=None,pi_override=None,
                return_diagnostics=False):
        rho,pi=self.descriptors(x)
        if rho_override is not None:rho=rho_override.to(rho)
        if pi_override is not None:pi=pi_override.to(pi)
        mean=self.target_mean.to(x)
        spread=self.target_sd.to(x)
        dynamic_rho=self.rho_gain*(rho-mean[0])/spread[0]
        dynamic_pi=self.pi_gain*(pi[:,0]-mean[1])/spread[1]
        hidden=self.anchor.stem(x)
        ratios=[]
        for layer,block in enumerate(self.anchor.blocks):
            base_gate=block[0](self.anchor.norms[layer](hidden))
            gate_rms=base_gate.square().mean(dim=-1,keepdim=True).add(1e-12).sqrt()
            modulation=gate_rms*(self.static_gate[layer] + self.scale*(
                dynamic_rho[:,None]*self.rho_gate[layer] +
                dynamic_pi[:,None]*self.pi_gate[layer]))
            hidden=hidden+block[2](block[1](base_gate+modulation))
            if return_diagnostics:
                ratios.append((modulation.square().mean().sqrt() /
                               base_gate.square().mean().sqrt().clamp_min(1e-12)))
        self.last={"rho":rho,"pi":pi,"dynamic_rho":dynamic_rho,
                   "dynamic_pi":dynamic_pi,
                   "layer_ratios":torch.stack(ratios) if ratios else None}
        return self.anchor.output(hidden)
