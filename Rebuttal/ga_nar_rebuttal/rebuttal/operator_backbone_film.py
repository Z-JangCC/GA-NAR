"""A same-backbone FiLM control for the GypJ operator comparison."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class FiLMModulator(nn.Module):
    """Input-conditioned affine preactivation modulation.

    The two-layer controller has 66,020 parameters for the IEEE width-410
    backbone, versus 65,935 for the GA-NAR adapter (0.13% relative gap).
    Zero gates make the initial function exactly the original backbone.
    """

    def __init__(self, input_dim: int, widths: tuple[int, ...], hidden: int = 37):
        super().__init__()
        self.controller = nn.Sequential(nn.Linear(input_dim, hidden), nn.SiLU(),
                                        nn.Linear(hidden, 2 * sum(widths)))
        self.gates = nn.Parameter(torch.zeros(len(widths)))
        self.widths = widths

    def prepare(self, x: torch.Tensor):
        values = self.controller(x)
        chunks = []
        start = 0
        for width in self.widths:
            gamma, beta = values[:, start:start + width], values[:, start + width:start + 2 * width]
            chunks.append((gamma, beta))
            start += 2 * width
        return chunks

    def shift(self, preactivation: torch.Tensor, layer: int, state):
        gamma, beta = state[layer]
        shape = (len(gamma), gamma.shape[1]) + (1,) * (preactivation.ndim - 2)
        gamma, beta = gamma.reshape(shape), beta.reshape(shape)
        gate = self.gates[layer].tanh()
        return gate * (gamma * preactivation + beta)


class DeepONetWithFiLM(nn.Module):
    def __init__(self, backbone: nn.Module, *, hidden: int = 37):
        super().__init__()
        self.backbone = backbone
        input_dim = backbone.branch[0].in_features
        width = backbone.branch[0].out_features
        self.modulator = FiLMModulator(input_dim, (width, width), hidden=hidden)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        state = self.modulator.prepare(x)
        branch = self.backbone.branch
        hidden = branch[0](x)
        hidden = branch[1](hidden + self.modulator.shift(hidden, 0, state))
        hidden = branch[2](hidden)
        hidden = branch[3](hidden + self.modulator.shift(hidden, 1, state))
        coefficients = branch[4](hidden)
        result = (coefficients @ self.backbone.trunk.T) / (self.backbone.rank ** 0.5)
        result = result + self.backbone.input_skip(x)
        if return_aux:
            # Keep the shared low-label trainer interface while assigning no
            # auxiliary supervision to this generic FiLM control.
            aux = {"rho": x.new_zeros(len(x)), "pi": x.new_zeros((len(x), 2))}
            return result, aux
        return result
