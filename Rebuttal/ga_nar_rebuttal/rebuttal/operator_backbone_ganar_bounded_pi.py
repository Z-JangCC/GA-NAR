"""Bounded learned map from physical pi to neural branch weight."""
from __future__ import annotations

import torch
from torch import nn

from rebuttal.operator_backbone_ganar import SubspaceModulator
from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR


class BoundedPiModulator(SubspaceModulator):
    def __init__(self, input_dim, widths, projector, *, adapter_scale=.1):
        super().__init__(input_dim, widths, projector, adapter_scale=adapter_scale)
        self.pi_gain_raw = nn.Parameter(torch.zeros(len(widths)))
        self.pi_bias_raw = nn.Parameter(torch.zeros(len(widths)))

    def shift(self, preactivation, layer, state):
        dominant, complement, auxiliary = state
        pi = auxiliary["pi"].clamp(1e-6, 1 - 1e-6)
        logit = torch.log(pi[:, 0] / pi[:, 1])
        gain = 1 + .75 * torch.tanh(self.pi_gain_raw[layer])
        bias = .5 * torch.tanh(self.pi_bias_raw[layer])
        dominant_weight = torch.sigmoid(gain * logit + bias)
        mapped = torch.stack((dominant_weight, 1 - dominant_weight), dim=-1)
        return super().shift(preactivation, layer,
                             (dominant, complement, {**auxiliary, "pi": mapped}))


class PairedDeepONetWithBoundedPi(PairedDeepONetWithGANR):
    def __init__(self, backbone, projector, *, adapter_scale=.1):
        super().__init__(backbone, projector, adapter_scale=adapter_scale)
        width = backbone.branch[0].out_features
        self.modulator = BoundedPiModulator(
            backbone.branch[0].in_features, (width, width), projector,
            adapter_scale=adapter_scale)
