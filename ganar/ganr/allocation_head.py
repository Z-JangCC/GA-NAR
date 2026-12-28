from __future__ import annotations
import torch
from torch import nn


class AllocationHead(nn.Module):
    """Predict the three neural allocation variables used by GANR.

    ``rho`` and ``pi`` are the original GA-NAR heads.  ``beta`` is the
    layer-wise allocation head and is deliberately kept as a separate linear
    projection so that the protocol can replace its output with a fixed
    uniform allocation for the UniformDepth control.
    """

    def __init__(self, hidden_dim: int = 128, feature_dim: int = 32,
                 n_layers: int = 4, include_beta: bool = True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_dim, feature_dim), nn.SiLU())
        self.rho = nn.Linear(feature_dim, 1)
        self.pi = nn.Linear(feature_dim, 2)
        self.include_beta = include_beta
        self.beta = nn.Linear(feature_dim, n_layers) if include_beta else None
        for head in (self.rho, self.pi, self.beta):
            if head is not None:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(self, h):
        g = self.net(h)
        rho = torch.sigmoid(self.rho(g)).squeeze(-1)
        pi = torch.softmax(self.pi(g), -1)
        beta = torch.softmax(self.beta(g), -1) if self.beta is not None else None
        return rho, pi, beta
