"""GA-NAR preactivation adapters for unchanged DeepONet and FNO backbones.

The backbone is held fixed in this plug-in experiment. Physics and generic
variants have identical trainable topology; only their projector and the
assignment of train-only descriptor targets differ.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SubspaceModulator(nn.Module):
    def __init__(self, input_dim: int, widths: tuple[int, ...], projector,
                 *, code_dim: int = 32, control_dim: int = 32,
                 adapter_scale: float = 0.01):
        super().__init__()
        matrix = torch.as_tensor(projector, dtype=torch.float64)
        if matrix.shape != (input_dim, input_dim):
            raise ValueError("projector dimension does not match the input")
        if not torch.allclose(matrix, matrix.T, atol=1e-10, rtol=0):
            raise ValueError("projector is not symmetric")
        if not torch.allclose(matrix @ matrix, matrix, atol=1e-10, rtol=0):
            raise ValueError("projector is not idempotent")
        if not 1 <= round(float(matrix.trace())) < input_dim:
            raise ValueError("projector rank must be nontrivial")
        self.register_buffer("projector", matrix.float())
        self.register_buffer("complement", (torch.eye(input_dim) - matrix).float())
        self.adapter_scale = adapter_scale
        self.dominant_encoder = nn.Sequential(nn.Linear(input_dim, code_dim), nn.SiLU())
        self.complement_encoder = nn.Sequential(nn.Linear(input_dim, code_dim), nn.SiLU())
        self.controller = nn.Sequential(nn.Linear(input_dim + 2 * code_dim, control_dim), nn.SiLU())
        self.rho_head = nn.Linear(control_dim, 1)
        self.pi_head = nn.Linear(control_dim, 2)
        self.beta_head = nn.Linear(control_dim, len(widths))
        self.dominant_layers = nn.ModuleList(nn.Linear(code_dim, width) for width in widths)
        self.complement_layers = nn.ModuleList(nn.Linear(code_dim, width) for width in widths)
        # A zero gate guarantees that the paired pretrained backbone is the
        # exact starting function without disconnecting any controller head.
        self.gates = nn.Parameter(torch.zeros(len(widths)))

    def prepare(self, x: torch.Tensor):
        dominant = self.dominant_encoder(F.linear(x, self.projector.to(x)))
        complement = self.complement_encoder(F.linear(x, self.complement.to(x)))
        shared = self.controller(torch.cat((x, dominant, complement), dim=-1))
        rho = self.rho_head(shared).sigmoid().squeeze(-1)
        pi = self.pi_head(shared).softmax(dim=-1)
        beta = self.beta_head(shared).softmax(dim=-1)
        return dominant, complement, {"rho": rho, "pi": pi, "beta": beta}

    def shift(self, preactivation: torch.Tensor, layer: int, state) -> torch.Tensor:
        dominant, complement, aux = state
        pi = aux["pi"]
        raw = (pi[:, :1].sqrt() * self.dominant_layers[layer](dominant)
               + pi[:, 1:].sqrt() * self.complement_layers[layer](complement))
        shape = (len(raw), raw.shape[1]) + (1,) * (preactivation.ndim - 2)
        raw = raw.reshape(shape).expand_as(preactivation)
        raw_rms = raw.square().mean(dim=tuple(range(1, raw.ndim)), keepdim=True).sqrt()
        base_rms = preactivation.square().mean(dim=tuple(range(1, preactivation.ndim)), keepdim=True).sqrt()
        factor = (self.adapter_scale * self.gates[layer].tanh()
                  * aux["rho"] * aux["beta"][:, layer].sqrt())
        factor = factor.reshape((len(raw),) + (1,) * (raw.ndim - 1))
        return factor * raw / (raw_rms + 1e-12) * base_rms


class DeepONetWithGANR(nn.Module):
    def __init__(self, backbone: nn.Module, projector, *, adapter_scale: float = 0.01):
        super().__init__()
        self.backbone = backbone
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        input_dim = backbone.branch[0].in_features
        width = backbone.branch[0].out_features
        self.modulator = SubspaceModulator(input_dim, (width, width), projector,
                                           adapter_scale=adapter_scale)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        state = self.modulator.prepare(x)
        branch = self.backbone.branch
        hidden = branch[0](x)
        hidden = branch[1](hidden + self.modulator.shift(hidden, 0, state))
        hidden = branch[2](hidden)
        hidden = branch[3](hidden + self.modulator.shift(hidden, 1, state))
        coefficients = branch[4](hidden)
        result = (coefficients @ self.backbone.trunk.T) / math.sqrt(self.backbone.rank)
        result = result + self.backbone.input_skip(x)
        return (result, state[2]) if return_aux else result


class HeatFNOWithGANR(nn.Module):
    def __init__(self, backbone: nn.Module, projector, *, adapter_scale: float = 0.01):
        super().__init__()
        self.backbone = backbone
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        self.modulator = SubspaceModulator(backbone.fno.q_dim,
                                           (backbone.fno.width,) * 3, projector,
                                           adapter_scale=adapter_scale)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        state = self.modulator.prepare(x)
        fno = self.backbone.fno
        q = x * fno.q_scale.to(x) + fno.q_mean.to(x)
        source = 10 * (1 + .05 * torch.einsum("bq,xyq->bxy", q, fno.basis.to(x)))
        count = len(x)
        coordinate = torch.linspace(0, 1, 25, device=x.device, dtype=x.dtype)
        xx = coordinate[None, None, :, None].expand(count, 1, 25, 25)
        yy = coordinate[None, None, None, :].expand(count, 1, 25, 25)
        hidden = fno.lift(torch.cat((source[:, None], xx, yy), dim=1))
        hidden = F.pad(hidden, (0, fno.padding, 0, fno.padding))
        for layer, (spectral, local) in enumerate(zip(fno.spectral, fno.local)):
            preactivation = spectral(hidden) + local(hidden)
            if layer < 3:
                preactivation = preactivation + self.modulator.shift(preactivation, layer, state)
                hidden = F.gelu(preactivation)
            else:
                hidden = preactivation
        hidden = hidden[:, :, :25, :25]
        field = fno.proj2(F.gelu(fno.proj1(hidden)))[:, 0, 1:-1, 1:-1]
        result = self.backbone.anchor(x) + field.reshape(count, -1)
        return (result, state[2]) if return_aux else result
