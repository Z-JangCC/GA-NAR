"""Contrast-calibrated allocation from train-center response statistics."""

from __future__ import annotations

import torch

from rebuttal.model_v69 import CalibratedGANR


class ContrastCalibratedGANR(CalibratedGANR):
    def __init__(self, *args, allocation_mean: float,
                 allocation_sd: float, allocation_gain: float = .25,
                 exact_uniform: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < allocation_mean < 1 or allocation_sd < 0 or allocation_gain <= 0:
            raise ValueError("invalid train-center allocation calibration")
        self.register_buffer("allocation_mean", torch.tensor(allocation_mean))
        self.register_buffer("allocation_sd", torch.tensor(allocation_sd))
        self.allocation_gain = allocation_gain
        self.exact_uniform = exact_uniform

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
        pi = torch.softmax(self.pi_head(shared), dim=-1)
        if self.exact_uniform:
            calibrated = torch.full_like(pi[:, 0], .5)
        else:
            mean = self.allocation_mean.to(dtype=x.dtype, device=x.device)
            sd = self.allocation_sd.to(dtype=x.dtype, device=x.device).clamp_min(1e-8)
            z = ((pi[:, 0] - mean) / sd).clamp(-2, 2)
            calibrated = torch.sigmoid(torch.logit(mean) + self.allocation_gain * z)
        override = dict(controls or {})
        override["pi"] = torch.stack((calibrated, 1 - calibrated), dim=-1)
        return super().forward(x, return_aux=return_aux,
                               return_diagnostics=return_diagnostics,
                               controls=override,
                               projector_override=projector_override)
