"""Differentiable heat-FEM residual matching ganar.systems.NonlinearHeatFEM."""

from __future__ import annotations

import numpy as np
import torch

from ganar.systems import make_system


class HeatFEMTorchResidual:
    def __init__(self, z_mean: np.ndarray, z_scale: np.ndarray):
        fem = make_system("nonlinear_heat_fem")
        self.elem_int = torch.as_tensor(fem.elem_int, dtype=torch.long)
        self.grads = torch.as_tensor(fem.elem_grads, dtype=torch.float64)
        self.quad_N = torch.as_tensor(fem.quad_N, dtype=torch.float64)
        self.quad_w = torch.as_tensor(fem.quad_w, dtype=torch.float64)
        xy = fem.quad_xy
        basis = np.stack([
            np.sin(a * np.pi * xy[..., 0]) * np.sin(b * np.pi * xy[..., 1])
            for a, b in fem.modes
        ], axis=-1)
        self.basis = torch.as_tensor(basis, dtype=torch.float64)
        self.z_mean = torch.as_tensor(z_mean, dtype=torch.float64)
        self.z_scale = torch.as_tensor(z_scale, dtype=torch.float64)

    def __call__(self, y_standardized: torch.Tensor,
                 q_physical: torch.Tensor) -> torch.Tensor:
        device = y_standardized.device
        z = y_standardized.double() * self.z_scale.to(device) + self.z_mean.to(device)
        q = q_physical.to(device=device, dtype=torch.float64)
        elem_int = self.elem_int.to(device)
        safe = elem_int.clamp_min(0)
        tv = z[:, safe]
        tv = torch.where((elem_int >= 0)[None, :, :], tv, torch.zeros_like(tv))
        grads = self.grads.to(device)
        N = self.quad_N.to(device)
        w = self.quad_w.to(device)
        basis = self.basis.to(device)
        grad_t = torch.einsum("eai,bea->bei", grads, tv)
        temperature = torch.einsum("ega,bea->beg", N, tv)
        gradient_term = torch.einsum("eai,bei->bea", grads, grad_t)
        source = 10 * (1 + .05 * torch.einsum("egk,bk->beg", basis, q))
        local = w[None, :, :, None] * (
            (1 + temperature.square())[:, :, :, None] *
            gradient_term[:, :, None, :]
            + .1 * temperature[:, :, :, None].pow(3) * N[None, :, :, :]
            - source[:, :, :, None] * N[None, :, :, :]
        )
        out = torch.zeros((len(z), z.shape[1]), dtype=torch.float64, device=device)
        for node in range(3):
            good = elem_int[:, node] >= 0
            out.index_add_(1, elem_int[good, node], local[:, good, :, node].sum(dim=2))
        return out
