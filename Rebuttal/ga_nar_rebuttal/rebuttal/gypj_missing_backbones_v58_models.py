"""Backbone-compatible FNO and PINN variants for the missing GypJ cells."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from rebuttal.operator_backbone_ganar import SubspaceModulator


class SpectralConv1d(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, dtype=torch.cfloat) /
                                   (width * width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spectrum = torch.fft.rfft(x)
        out = torch.zeros(x.shape[0], x.shape[1], spectrum.shape[-1],
                          dtype=spectrum.dtype, device=x.device)
        k = min(self.modes, spectrum.shape[-1])
        out[:, :, :k] = torch.einsum("bim,iom->bom", spectrum[:, :, :k],
                                      self.weight[:, :, :k].to(spectrum.dtype))
        return torch.fft.irfft(out, n=x.shape[-1])


class VectorFNO1D(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, width: int = 32):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.width = width
        self.field = nn.Linear(input_dim, output_dim)
        self.lift = nn.Conv1d(2, width, 1)
        self.spectral = nn.ModuleList(SpectralConv1d(width, 12) for _ in range(4))
        self.local = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(4))
        self.project = nn.Conv1d(width, 1, 1)
        self.skip = nn.Linear(input_dim, output_dim)
        self.register_buffer("coordinate", torch.linspace(0, 1, output_dim)[None, None])

    def forward(self, x: torch.Tensor, modulator=None, *, return_aux=False):
        field = self.field(x)[:, None]
        coordinate = self.coordinate.to(x).expand(len(x), 1, -1)
        hidden = self.lift(torch.cat((field, coordinate), dim=1))
        state = modulator.prepare(x) if modulator is not None else None
        for layer, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            preactivation = spectral(hidden) + local(hidden)
            if layer < 3:
                if state is not None:
                    preactivation = preactivation + modulator.shift(preactivation, layer, state)
                hidden = F.gelu(preactivation)
            else:
                hidden = preactivation
        result = self.project(hidden)[:, 0] + self.skip(x)
        return (result, state[2]) if return_aux else result


class TanhPINN(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, width: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.input = nn.Linear(input_dim, width)
        self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.output = nn.Linear(width, output_dim)

    def forward(self, x: torch.Tensor, modulator=None, *, return_aux=False):
        state = modulator.prepare(x) if modulator is not None else None
        h = self.input(x)
        if state is not None:
            h = h + modulator.shift(h, 0, state)
        h = torch.tanh(h)
        for layer, linear in enumerate(self.hidden, start=1):
            h = linear(h)
            if state is not None:
                h = h + modulator.shift(h, layer, state)
            h = torch.tanh(h)
        result = self.output(h)
        return (result, state[2]) if return_aux else result


class WithGANR(nn.Module):
    def __init__(self, backbone: nn.Module, projector, kind: str, scale: float):
        super().__init__()
        self.backbone = backbone
        self.kind = kind
        width = backbone.width if kind == "fno1d" else backbone.input.out_features
        layers = 3 if kind == "fno1d" else 4
        self.modulator = SubspaceModulator(backbone.input_dim, (width,) * layers,
                                           projector, adapter_scale=scale)

    def forward(self, x: torch.Tensor, *, return_aux=False):
        return self.backbone(x, self.modulator, return_aux=return_aux)


def real_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() * (2 if parameter.is_complex() else 1)
               for parameter in model.parameters() if parameter.requires_grad)
