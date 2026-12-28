"""Separate mean branch preference from input-dependent response allocation."""
from __future__ import annotations

import torch
from torch import nn

from rebuttal.operator_backbone_ganar import SubspaceModulator
from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR


class CenteredPiModulator(SubspaceModulator):
    def __init__(self, input_dim, widths, projector, *, train_pi_mean, adapter_scale=.1):
        super().__init__(input_dim, widths, projector, adapter_scale=adapter_scale)
        if not 0 < train_pi_mean < 1:
            raise ValueError("train_pi_mean must lie strictly inside (0, 1)")
        mean = torch.tensor(float(train_pi_mean), dtype=torch.float32)
        self.register_buffer("train_pi_logit", torch.logit(mean))
        self.pi_baseline_raw = nn.Parameter(torch.zeros(len(widths)))
        self.pi_deviation_raw = nn.Parameter(torch.zeros(len(widths)))

    def shift(self, preactivation, layer, state):
        dominant, complement, auxiliary = state
        pi = auxiliary["pi"].clamp(1e-6, 1 - 1e-6)
        deviation = torch.log(pi[:, 0] / pi[:, 1]) - self.train_pi_logit.to(pi)
        gain = 2 * torch.sigmoid(self.pi_deviation_raw[layer])
        baseline = 2 * torch.tanh(self.pi_baseline_raw[layer])
        dominant_weight = torch.sigmoid(baseline + gain * deviation)
        mapped = torch.stack((dominant_weight, 1 - dominant_weight), dim=-1)
        return super().shift(preactivation, layer,
                             (dominant, complement, {**auxiliary, "pi": mapped}))


class PairedDeepONetWithCenteredPi(PairedDeepONetWithGANR):
    def __init__(self, backbone, projector, *, train_pi_mean, adapter_scale=.1):
        super().__init__(backbone, projector, adapter_scale=adapter_scale)
        width = backbone.branch[0].out_features
        self.modulator = CenteredPiModulator(
            backbone.branch[0].in_features, (width, width), projector,
            train_pi_mean=train_pi_mean, adapter_scale=adapter_scale)
