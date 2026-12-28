"""Layer-wise GANR on the unchanged archived Kuramoto DeepONet backbone."""

from __future__ import annotations

import math

import torch
from torch import nn

from rebuttal.operator_backbone_ganar import SubspaceModulator


class PairedDeepONetWithGANR(nn.Module):
    def __init__(self, backbone: nn.Module, projector, *, adapter_scale: float = .01):
        super().__init__()
        self.backbone = backbone
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        d = backbone.branch[0].in_features
        width = backbone.branch[0].out_features
        self.modulator = SubspaceModulator(d, (width, width), projector,
                                           adapter_scale=adapter_scale)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        state = self.modulator.prepare(x)
        branch = self.backbone.branch
        hidden = branch[0](x)
        hidden = branch[1](hidden + self.modulator.shift(hidden, 0, state))
        hidden = branch[2](hidden)
        hidden = branch[3](hidden + self.modulator.shift(hidden, 1, state))
        coefficients = branch[4](hidden)
        trunk = self.backbone.trunk(self.backbone.coordinates.to(x))
        prediction = (self.backbone.anchor(x)
                      + (coefficients @ trunk.T) / math.sqrt(self.backbone.rank)
                      + self.backbone.input_skip(x))
        return (prediction, state[2]) if return_aux else prediction
