"""Centered physical gate with low-capacity dual-subspace directions."""
from __future__ import annotations

import torch
from torch import nn

from rebuttal.centered_v99_gate_v1 import CenteredV99Gate


class GeometryAlignedV99Gate(CenteredV99Gate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.rho_gate
        del self.pi_gate
        self.rho_scalar = nn.Parameter(torch.zeros(4))
        self.pi_scalar = nn.Parameter(torch.zeros(4))

    def forward(self, x, *, rho_override=None, pi_override=None,
                return_diagnostics=False):
        rho, pi = self.descriptors(x)
        if rho_override is not None:
            rho = rho_override.to(rho)
        if pi_override is not None:
            pi = pi_override.to(pi)
        means = self.target_mean.to(x)
        spread = self.target_sd.to(x)
        dr = self.rho_gain * (rho-means[0]) / spread[0]
        dp = self.pi_gain * (pi[:, 0]-means[1]) / spread[1]
        projector = self.base.projector.to(x)
        dominant = self.base.dominant_encoder(x @ projector.T)
        complement = self.base.complement_encoder(x-x @ projector.T)
        shared = self.base.controller(torch.cat((x, dominant, complement), dim=-1))
        beta = torch.softmax(self.base.beta_head(shared)/self.base.beta_temperature, dim=-1)
        pi_mean = torch.stack((means[1], 1-means[1]))
        effective_pi = torch.softmax(pi_mean.clamp_min(1e-12).log() /
                                     self.base.log_allocation_temperature.exp(), dim=-1)
        hidden = self.base.backbone.stem(x)
        ratios = []
        for layer, block in enumerate(self.base.backbone.blocks):
            base_gate, value = block.base_terms(hidden)
            geometry = self.base.layer_geometry[layer]
            dominant_raw = geometry["dominant"](dominant)
            complement_raw = geometry["complement"](complement)
            dominant_unit = dominant_raw / dominant_raw.square().mean(
                dim=-1, keepdim=True).add(1e-12).sqrt()
            complement_unit = complement_raw / complement_raw.square().mean(
                dim=-1, keepdim=True).add(1e-12).sqrt()
            allocated = (effective_pi[0].sqrt()*dominant_unit +
                         effective_pi[1].sqrt()*complement_unit)
            gate_rms = base_gate.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt()
            base_modulation = (self.base.adapter_scale*means[0]*
                               beta[:, layer:layer+1].sqrt()*allocated*gate_rms)
            correction = gate_rms*(self.static_gate[layer] + self.scale*(
                dr[:, None]*self.rho_scalar[layer]*dominant_unit +
                dp[:, None]*self.pi_scalar[layer]*complement_unit))
            hidden = block.update(hidden, base_gate+base_modulation+correction, value)
            if return_diagnostics:
                ratios.append(correction.square().mean().sqrt() /
                              base_gate.square().mean().sqrt().clamp_min(1e-12))
        self.last = {"rho": rho, "pi": pi, "dr": dr, "dp": dp,
                     "layer_ratios": torch.stack(ratios) if ratios else None}
        return self.base.backbone.output(hidden)
