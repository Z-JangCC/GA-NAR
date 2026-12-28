"""Differentiable IEEE-118 residual bound to the existing physical system."""

from __future__ import annotations

import torch
from torch import nn

from ganar.systems import make_system


class IEEE118TorchResidual(nn.Module):
    def __init__(self, retained_output_indices, removed_output_indices,
                 fixed_output_values):
        super().__init__()
        system = make_system("ieee118_acpf")
        ybus = system.Ybus.toarray()
        self.register_buffer("y_real", torch.as_tensor(ybus.real, dtype=torch.float64))
        self.register_buffer("y_imag", torch.as_tensor(ybus.imag, dtype=torch.float64))
        self.register_buffer("base_voltage", torch.as_tensor(system.bus[:, 7], dtype=torch.float64))
        self.register_buffer("pg", torch.as_tensor(system.Pg, dtype=torch.float64))
        self.register_buffer("qg", torch.as_tensor(system.Qg, dtype=torch.float64))
        self.register_buffer("pd0", torch.as_tensor(system.Pd0, dtype=torch.float64))
        self.register_buffer("qd0", torch.as_tensor(system.Qd0, dtype=torch.float64))
        self.register_buffer("non_slack", torch.as_tensor(system.non_slack, dtype=torch.long))
        self.register_buffer("pq", torch.as_tensor(system.pq, dtype=torch.long))
        self.register_buffer("load_buses", torch.as_tensor(system.load_buses, dtype=torch.long))
        retained = torch.as_tensor(retained_output_indices, dtype=torch.long)
        removed = torch.as_tensor(removed_output_indices, dtype=torch.long)
        fixed = torch.as_tensor(fixed_output_values, dtype=torch.float64)
        if (len(retained) != 180 or len(removed) != 1 or
                len(torch.unique(torch.cat((retained, removed)))) != 181 or
                fixed.shape != (1,)):
            raise ValueError("IEEE reduced-output protocol must retain 180 of 181 states")
        self.register_buffer("retained", retained)
        self.register_buffer("removed", removed)
        self.register_buffer("fixed", fixed)

    def forward(self, reduced_state: torch.Tensor,
                parameter: torch.Tensor) -> torch.Tensor:
        if (reduced_state.ndim != 2 or reduced_state.shape[1] != 180 or
                parameter.ndim != 2 or parameter.shape != (len(reduced_state), 99)):
            raise ValueError("IEEE residual expects [batch,180] states and [batch,99] inputs")
        state = torch.empty((len(reduced_state), 181), dtype=torch.float64,
                            device=reduced_state.device)
        state[:, self.retained] = reduced_state.to(torch.float64)
        state[:, self.removed] = self.fixed
        theta = torch.zeros((len(state), 118), dtype=torch.float64,
                            device=state.device)
        theta[:, self.non_slack] = state[:, :117]
        voltage = self.base_voltage.expand(len(state), -1).clone()
        voltage[:, self.pq] = state[:, 117:]
        v_real = voltage * torch.cos(theta)
        v_imag = voltage * torch.sin(theta)
        i_real = v_real @ self.y_real.T - v_imag @ self.y_imag.T
        i_imag = v_real @ self.y_imag.T + v_imag @ self.y_real.T
        p_calculated = v_real * i_real + v_imag * i_imag
        q_calculated = v_imag * i_real - v_real * i_imag
        loading = torch.ones((len(state), 118), dtype=torch.float64,
                             device=state.device)
        loading[:, self.load_buses] = parameter.to(torch.float64)
        p_specified = self.pg - loading * self.pd0
        q_specified = self.qg - loading * self.qd0
        return torch.cat((p_specified[:, self.non_slack] - p_calculated[:, self.non_slack],
                          q_specified[:, self.pq] - q_calculated[:, self.pq]), dim=1)
