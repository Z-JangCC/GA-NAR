"""Branch-balanced GANR with orthogonalized preactivation geometry channels."""

from __future__ import annotations

import torch

from rebuttal.model_v69 import CalibratedGANR


class OrthogonalBranchGANR(CalibratedGANR):
    def forward(self, x: torch.Tensor, *, return_aux: bool = False,
                return_diagnostics: bool = False, controls: dict | None = None,
                projector_override: torch.Tensor | None = None):
        projector = self.projector if projector_override is None else projector_override
        projector = projector.to(dtype=x.dtype, device=x.device)
        dominant_input = x @ projector.T
        complement_input = x - dominant_input
        dominant = self.dominant_encoder(dominant_input)
        complement = self.complement_encoder(complement_input)
        shared = self.controller(torch.cat((x, dominant, complement), dim=-1))
        rho = torch.sigmoid(self.rho_head(shared)).squeeze(-1)
        pi = torch.softmax(self.pi_head(shared), dim=-1)
        beta = torch.softmax(self.beta_head(shared) / self.beta_temperature, dim=-1)
        if controls:
            rho = controls.get("rho", rho)
            pi = controls.get("pi", pi)
            beta = controls.get("beta", beta)
        effective_pi = torch.softmax(
            pi.clamp_min(1e-12).log() / self.log_allocation_temperature.exp(), dim=-1)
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
            complement_orthogonal = complement_unit - (
                complement_unit * dominant_unit).mean(dim=-1, keepdim=True) * dominant_unit
            complement_orthogonal = complement_orthogonal / complement_orthogonal.square().mean(
                dim=-1, keepdim=True).add(1e-12).sqrt()
            allocated = (effective_pi[:, :1].sqrt() * dominant_unit +
                         effective_pi[:, 1:].sqrt() * complement_orthogonal)
            gate_rms = base_gate.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt()
            layer_scale = (self.layer_scale[layer] if self.learnable_layer_scale else
                           x.new_tensor(1.0))
            modulation = (self.adapter_scale * layer_scale * rho[:, None] *
                          beta[:, layer:layer + 1].sqrt() * allocated * gate_rms)
            hidden = block.update(hidden, base_gate + modulation, value)
            if return_diagnostics:
                diagnostics.append({"dominant_unit": dominant_unit,
                                    "complement_unit": complement_orthogonal,
                                    "effective_pi": effective_pi,
                                    "modulation": modulation})
        prediction = self.backbone.output(hidden)
        aux = {"rho": rho, "pi": pi, "beta": beta}
        self.last_diagnostics = diagnostics if return_diagnostics else None
        return (prediction, aux) if return_aux else prediction
