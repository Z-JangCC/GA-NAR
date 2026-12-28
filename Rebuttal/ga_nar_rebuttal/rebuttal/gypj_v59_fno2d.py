"""Eight-by-eight Fourier operator and centered GA-NAR adapter for Kuramoto."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ganar.models.fno import SpectralConv2d
from rebuttal.operator_backbone_ganar_centered_pi import CenteredPiModulator


class KuramotoFNO2D(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        self.field = nn.Linear(63, 64)
        self.lift = nn.Conv2d(3, width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(width, width, 3, 3)
                                      for _ in range(4))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(4))
        self.project = nn.Conv2d(width, 1, 1)
        self.skip = nn.Linear(63, 63)
        axis = torch.linspace(0, 1, 8)
        gx, gy = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((gx, gy))[None])

    def forward(self, x: torch.Tensor, modulator=None, *, return_aux=False):
        source = self.field(x).reshape(len(x), 1, 8, 8)
        coords = self.coordinates.to(x).expand(len(x), -1, -1, -1)
        hidden = self.lift(torch.cat((source, coords), dim=1))
        state = modulator.prepare(x) if modulator is not None else None
        for layer, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            pre = spectral(hidden) + local(hidden)
            if layer < 3:
                if state is not None:
                    pre = pre + modulator.shift(pre, layer, state)
                hidden = F.gelu(pre)
            else:
                hidden = pre
        result = self.project(hidden).reshape(len(x), 64)[:, :63] + self.skip(x)
        return (result, state[2]) if return_aux else result


class KuramotoFNO2DWithGANR(nn.Module):
    def __init__(self, backbone, projector, mean_pi, scale=.1):
        super().__init__()
        self.backbone = backbone
        self.modulator = CenteredPiModulator(
            63, (backbone.lift.out_channels,) * 3, projector,
            train_pi_mean=mean_pi, adapter_scale=scale)

    def forward(self, x: torch.Tensor, *, return_aux=False):
        return self.backbone(x, self.modulator, return_aux=return_aux)


def real_parameters(model):
    return sum(p.numel() * (2 if p.is_complex() else 1)
               for p in model.parameters() if p.requires_grad)
