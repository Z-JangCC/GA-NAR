"""Make physical pi the relative energy of normalized GANR channels."""
from __future__ import annotations

import torch

from rebuttal.operator_backbone_ganar import SubspaceModulator
from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR


class ChannelNormalizedModulator(SubspaceModulator):
    def shift(self, preactivation, layer, state):
        dominant, complement, auxiliary = state
        dominant_raw = self.dominant_layers[layer](dominant)
        complement_raw = self.complement_layers[layer](complement)
        dominant_rms = dominant_raw.square().mean(dim=1, keepdim=True).sqrt()
        complement_rms = complement_raw.square().mean(dim=1, keepdim=True).sqrt()
        # Pi weights now act on channels with equal per-sample RMS before mixing.
        pi = auxiliary["pi"]
        raw = (pi[:, :1].sqrt() * dominant_raw / (dominant_rms + 1e-12) +
               pi[:, 1:].sqrt() * complement_raw / (complement_rms + 1e-12))
        shape = (len(raw), raw.shape[1]) + (1,) * (preactivation.ndim - 2)
        raw = raw.reshape(shape).expand_as(preactivation)
        raw_rms = raw.square().mean(dim=tuple(range(1, raw.ndim)), keepdim=True).sqrt()
        base_rms = preactivation.square().mean(dim=tuple(range(1, preactivation.ndim)), keepdim=True).sqrt()
        factor = (self.adapter_scale * self.gates[layer].tanh() *
                  auxiliary["rho"] * auxiliary["beta"][:, layer].sqrt())
        factor = factor.reshape((len(raw),) + (1,) * (raw.ndim - 1))
        return factor * raw / (raw_rms + 1e-12) * base_rms


class PairedDeepONetWithChannelNormalizedGANR(PairedDeepONetWithGANR):
    def __init__(self, backbone, projector, *, adapter_scale=.1):
        super().__init__(backbone, projector, adapter_scale=adapter_scale)
        width = backbone.branch[0].out_features
        self.modulator = ChannelNormalizedModulator(
            backbone.branch[0].in_features, (width, width), projector,
            adapter_scale=adapter_scale)
