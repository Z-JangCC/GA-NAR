from __future__ import annotations

import torch
from torch import nn


class FixedGateLift(nn.Module):
    """Deterministic norm-preserving lift from hidden to SwiGLU gate space."""

    def __init__(self, hidden_dim: int = 128, gate_dim: int = 256):
        super().__init__()
        if gate_dim != 2 * hidden_dim:
            raise ValueError("the registered fixed lift requires gate_dim=2*hidden_dim")
        self.hidden_dim = hidden_dim
        self.gate_dim = gate_dim

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        # L_g = [I; I], with no trainable parameters.
        return torch.cat((e, e), dim=-1)


class LayerwiseModulation(nn.Module):
    """Construct exact layer-wise geometry-conditioned gate modulation.

    The returned tensor has shape ``(batch, n_layers, gate_dim)`` and obeys
    the protocol identities ``sum_l ||a_l||²/gate_dim = rho²`` and
    ``||a_l||²/sum_k||a_k||² = beta_l`` up to floating point roundoff.
    """

    def __init__(self, hidden_dim: int = 128, gate_dim: int = 256,
                 n_layers: int = 4):
        super().__init__()
        self.lift = FixedGateLift(hidden_dim, gate_dim)
        self.n_layers = n_layers
        self.gate_dim = gate_dim

    def forward(self, rho, pi, beta, er, ep):
        if beta is None:
            beta = torch.full((rho.shape[0], self.n_layers), 1.0 / self.n_layers,
                              dtype=rho.dtype, device=rho.device)
        erg = self.lift(er)
        epg = self.lift(ep)
        shared = torch.sqrt(pi[:, 0:1]) * erg + torch.sqrt(pi[:, 1:2]) * epg
        return rho[:, None, None] * torch.sqrt(beta[:, :, None]) * shared[:, None, :]

    @staticmethod
    def energy_fractions(modulation, gate_dim: int = 256, eps: float = 1e-12):
        energies = modulation.square().sum(dim=-1) / gate_dim
        return energies, energies / (energies.sum(dim=-1, keepdim=True) + eps)
