"""Structural Eq. (9)-(14) GANR candidate; certification depends on the gate."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ganar_lw_independent.models.common import PreNormActivationBlock, PreNormSwiGLUBlock


class ResidualBackbone(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, activation: str,
                 hidden_dim: int = 128, ff_width: int = 256, layers: int = 4):
        super().__init__()
        self.stem = nn.Linear(input_dim, hidden_dim)
        block = PreNormSwiGLUBlock if activation == "swiglu" else PreNormActivationBlock
        block_activation = "silu" if activation == "swiglu" else activation
        self.blocks = nn.ModuleList(
            block(hidden_dim, ff_width, block_activation) for _ in range(layers)
        )
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.stem(x)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden)


class BranchProjection(nn.Module):
    def __init__(self, adapter_dim: int, preactivation_dim: int,
                 rank: int, generator: torch.Generator):
        super().__init__()
        highway = torch.randn(preactivation_dim, adapter_dim, generator=generator)
        self.register_buffer("highway", highway / math.sqrt(adapter_dim))
        self.down = nn.Linear(adapter_dim, rank, bias=False)
        self.up = nn.Linear(rank, preactivation_dim, bias=False)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.normal_(self.up.weight, std=0.01)

    def forward(self, code: torch.Tensor) -> torch.Tensor:
        return F.linear(code, self.highway) + self.up(self.down(code))


class PaperFaithfulGANR(nn.Module):
    """Prediction graph from the submitted equations, without a legacy output skip.

    Geometry supervision is forbidden until the relevant target gate is
    certified. The current archived geometry assets are not certified.
    """

    def __init__(self, input_dim: int, output_dim: int, projector,
                 activation: str, *, hidden_dim: int = 128, ff_width: int = 256,
                 layers: int = 4, adapter_dim: int = 64, controller_dim: int = 32,
                 adapter_rank: int = 8, adapter_scale: float = 0.1,
                 beta_temperature: float = 1.0, highway_seed: int = 0,
                 learnable_layer_scale: bool = False):
        super().__init__()
        if not 0 <= adapter_scale or beta_temperature <= 0:
            raise ValueError("adapter scale must be nonnegative and temperature positive")
        matrix = torch.as_tensor(projector, dtype=torch.float64)
        if matrix.shape != (input_dim, input_dim):
            raise ValueError("projector has wrong shape")
        if not torch.allclose(matrix, matrix.T, rtol=0, atol=1e-10):
            raise ValueError("projector is not symmetric")
        if not torch.allclose(matrix @ matrix, matrix, rtol=0, atol=1e-10):
            raise ValueError("projector is not idempotent")
        rank = int(round(float(torch.trace(matrix))))
        if not 1 <= rank < input_dim:
            raise ValueError("projector must have nontrivial rank")
        self.register_buffer("projector", matrix.to(torch.float32))
        self.input_dim = input_dim
        self.activation = activation
        self.adapter_scale = float(adapter_scale)
        self.beta_temperature = float(beta_temperature)
        self.learnable_layer_scale = bool(learnable_layer_scale)
        self.backbone = ResidualBackbone(input_dim, output_dim, activation,
                                         hidden_dim, ff_width, layers)
        self.dominant_encoder = nn.Sequential(nn.Linear(input_dim, adapter_dim), nn.SiLU())
        self.complement_encoder = nn.Sequential(nn.Linear(input_dim, adapter_dim), nn.SiLU())
        self.controller = nn.Sequential(nn.Linear(input_dim + 2 * adapter_dim, controller_dim),
                                        nn.SiLU())
        self.rho_head = nn.Linear(controller_dim, 1)
        self.pi_head = nn.Linear(controller_dim, 2)
        self.beta_head = nn.Linear(controller_dim, layers)
        generator = torch.Generator().manual_seed(highway_seed)
        self.layer_geometry = nn.ModuleList([
            nn.ModuleDict({
                "dominant": BranchProjection(adapter_dim, ff_width, adapter_rank, generator),
                "complement": BranchProjection(adapter_dim, ff_width, adapter_rank, generator),
            }) for _ in range(layers)
        ])
        if self.learnable_layer_scale:
            self.layer_scale = nn.Parameter(torch.zeros(layers))
        self.last_diagnostics = None

    def forward(self, x: torch.Tensor, *, return_aux: bool = False,
                return_diagnostics: bool = False, controls: dict | None = None,
                projector_override: torch.Tensor | None = None):
        projector = self.projector if projector_override is None else projector_override
        projector = projector.to(dtype=x.dtype, device=x.device)
        x_dominant = x @ projector.T
        x_complement = x @ (torch.eye(self.input_dim, dtype=x.dtype, device=x.device) - projector).T
        dominant = self.dominant_encoder(x_dominant)
        complement = self.complement_encoder(x_complement)
        shared = self.controller(torch.cat((x, dominant, complement), dim=-1))
        rho = torch.sigmoid(self.rho_head(shared)).squeeze(-1)
        pi = torch.softmax(self.pi_head(shared), dim=-1)
        beta = torch.softmax(self.beta_head(shared) / self.beta_temperature, dim=-1)
        if controls:
            rho = controls.get("rho", rho)
            pi = controls.get("pi", pi)
            beta = controls.get("beta", beta)
        hidden = self.backbone.stem(x)
        diagnostics = []
        for layer, block in enumerate(self.backbone.blocks):
            base_gate, value = block.base_terms(hidden)
            geometry = self.layer_geometry[layer]
            raw = (torch.sqrt(pi[:, :1]) * geometry["dominant"](dominant)
                   + torch.sqrt(pi[:, 1:]) * geometry["complement"](complement))
            raw_rms = torch.sqrt(raw.square().mean(dim=-1, keepdim=True))
            gate_rms = torch.sqrt(base_gate.square().mean(dim=-1, keepdim=True))
            layer_scale = (self.layer_scale[layer] if self.learnable_layer_scale else
                           x.new_tensor(1.0))
            modulation = (self.adapter_scale * layer_scale * rho[:, None] *
                          torch.sqrt(beta[:, layer:layer + 1]) *
                          raw / (raw_rms + 1e-12) * gate_rms)
            modulated_gate = base_gate + modulation
            hidden = block.update(hidden, modulated_gate, value)
            if return_diagnostics:
                diagnostics.append({"base_gate": base_gate, "modulation": modulation,
                                    "modulated_gate": modulated_gate, "value": value})
        prediction = self.backbone.output(hidden)
        aux = {"rho": rho, "pi": pi, "beta": beta}
        self.last_diagnostics = diagnostics if return_diagnostics else None
        return (prediction, aux) if return_aux else prediction


def supervised_loss(prediction: torch.Tensor, target: torch.Tensor, aux: dict,
                    *, rho_target: torch.Tensor | None = None,
                    pi_target: torch.Tensor | None = None,
                    lambda_rho: float = 0.0, lambda_pi: float = 0.0,
                    certified: dict | None = None) -> tuple[torch.Tensor, dict]:
    certified = certified or {}
    if lambda_rho < 0 or lambda_pi < 0:
        raise ValueError("loss weights must be nonnegative")
    if lambda_rho and (not certified.get("rho") or rho_target is None):
        raise ValueError("rho supervision requires a certified train-only target")
    if lambda_pi and (not certified.get("pi") or pi_target is None):
        raise ValueError("pi supervision requires a certified train-only target")
    prediction_loss = (prediction - target).square().mean()
    rho_loss = ((aux["rho"] - rho_target).square().mean()
                if lambda_rho else prediction_loss.new_zeros(()))
    pi_loss = (0.5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                      torch.sqrt(pi_target.clamp_min(0))).square().sum(dim=-1).mean()
               if lambda_pi else prediction_loss.new_zeros(()))
    return prediction_loss + lambda_rho * rho_loss + lambda_pi * pi_loss, {
        "prediction": prediction_loss, "rho": rho_loss, "pi": pi_loss,
    }
