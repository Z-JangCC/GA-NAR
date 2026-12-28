"""Learn the response-mass-to-branch-weight map without changing its target head."""
from __future__ import annotations

import torch
from torch import nn

from rebuttal.operator_backbone_ganar import SubspaceModulator
from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR


class CalibratedPiModulator(SubspaceModulator):
    def __init__(self, input_dim, widths, projector, *, adapter_scale=.1):
        super().__init__(input_dim, widths, projector, adapter_scale=adapter_scale)
        self.pi_logit_gain = nn.Parameter(torch.ones(len(widths)))
        self.pi_logit_bias = nn.Parameter(torch.zeros(len(widths)))

    def shift(self, preactivation, layer, state):
        dominant, complement, auxiliary = state
        pi = auxiliary["pi"].clamp(1e-6, 1 - 1e-6)
        logit = torch.log(pi[:, 0] / pi[:, 1])
        dominant_weight = torch.sigmoid(
            self.pi_logit_gain[layer] * logit + self.pi_logit_bias[layer])
        mapped = torch.stack((dominant_weight, 1 - dominant_weight), dim=-1)
        return super().shift(preactivation, layer,
                             (dominant, complement, {**auxiliary, "pi": mapped}))


class PairedDeepONetWithCalibratedPi(PairedDeepONetWithGANR):
    def __init__(self, backbone, projector, *, adapter_scale=.1):
        super().__init__(backbone, projector, adapter_scale=adapter_scale)
        width = backbone.branch[0].out_features
        self.modulator = CalibratedPiModulator(
            backbone.branch[0].in_features, (width, width), projector,
            adapter_scale=adapter_scale)
