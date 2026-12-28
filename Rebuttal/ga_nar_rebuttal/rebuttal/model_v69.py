"""Branch-balanced GANR with a shared learned allocation calibration."""

from __future__ import annotations

import math

import torch
from torch import nn

from rebuttal.model_v68 import BranchBalancedGANR


class CalibratedGANR(BranchBalancedGANR):
    def __init__(self, *args, allocation_temperature: float = 1.0, **kwargs):
        super().__init__(*args, allocation_temperature=allocation_temperature, **kwargs)
        self.log_allocation_temperature = nn.Parameter(
            torch.tensor(math.log(allocation_temperature)))

    def forward(self, x: torch.Tensor, **kwargs):
        self.allocation_temperature = self.log_allocation_temperature.exp()
        return super().forward(x, **kwargs)
