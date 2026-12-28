"""Prospective branch-balanced GANR candidate shared by all LrKz arms."""

from __future__ import annotations

import torch

from rebuttal.model import PaperFaithfulGANR


class BranchBalancedGANR(PaperFaithfulGANR):
    def __init__(self, *args, allocation_temperature: float = 1.0, **kwargs):
        if allocation_temperature <= 0:
            raise ValueError("allocation temperature must be positive")
        super().__init__(*args, **kwargs)
        self.allocation_temperature = float(allocation_temperature)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False,
                return_diagnostics: bool = False, controls: dict | None = None,
                projector_override: torch.Tensor | None = None):
        projector = self.projector if projector_override is None else projector_override
        projector = projector.to(dtype=x.dtype, device=x.device)
        x_dominant = x @ projector.T
        x_complement = x - x_dominant
        dominant = self.dominant_encoder(x_dominant)
        complement = self.complement_encoder(x_complement)
        shared = self.controller(torch.cat((x, dominant, complement), dim=-1))
        rho = torch.sigmoid(self.rho_head(shared)).squeeze(-1)
        pi = torch.softmax(self.pi_head(shared), dim=-1)
        beta = torch.softmax(self.beta_head(shared) / self.beta_temperature, dim=-1)
        if controls:
            rho = controls.get("rho", rho)
            pi = controls.get("pi", pi)
            beta = controls.get("beta", beta)
        effective_pi = torch.softmax(
            pi.clamp_min(1e-12).log() / self.allocation_temperature, dim=-1)
        hidden = self.backbone.stem(x)
        diagnostics = []
        for layer, block in enumerate(self.backbone.blocks):
            base_gate, value = block.base_terms(hidden)
            geometry = self.layer_geometry[layer]
            dominant_raw = geometry["dominant"](dominant)
            complement_raw = geometry["complement"](complement)
            dominant_unit = dominant_raw / dominant_raw.square().mean(
                dim=-1, keepdim=True).add(1e-12).sqrt()
            complement_unit = complement_raw / complement_raw.square().mean(
                dim=-1, keepdim=True).add(1e-12).sqrt()
            allocated = (effective_pi[:, :1].sqrt() * dominant_unit +
                         effective_pi[:, 1:].sqrt() * complement_unit)
            gate_rms = base_gate.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt()
            layer_scale = (self.layer_scale[layer] if self.learnable_layer_scale else
                           x.new_tensor(1.0))
            modulation = (self.adapter_scale * layer_scale * rho[:, None] *
                          beta[:, layer:layer + 1].sqrt() * allocated * gate_rms)
            hidden = block.update(hidden, base_gate + modulation, value)
            if return_diagnostics:
                diagnostics.append({"base_gate": base_gate, "modulation": modulation,
                                    "dominant_unit": dominant_unit,
                                    "complement_unit": complement_unit,
                                    "effective_pi": effective_pi})
        prediction = self.backbone.output(hidden)
        aux = {"rho": rho, "pi": pi, "beta": beta}
        self.last_diagnostics = diagnostics if return_diagnostics else None
        return (prediction, aux) if return_aux else prediction
