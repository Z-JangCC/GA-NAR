from __future__ import annotations
import torch
from torch import nn
from ..ganr import (SubspaceBranch, orthogonal_embeddings, AllocationHead,
                    auxiliary_injection, LayerwiseModulation)
from .backbone import SwiGLUBackbone


class GeometryAdaptiveNonlinearRepresentation(nn.Module):
    MODES = {"layerwise", "uniform_depth", "prebackbone"}

    def __init__(self, d, m, projector, supervise_int=True, supervise_alloc=True,
                 mode="layerwise", hidden_dim=128, gate_dim=256, blocks=4,
                 branch_width=8):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown GANR mode: {mode}")
        self.register_buffer("P", torch.as_tensor(projector, dtype=torch.float32))
        self.d=d; self.m=m; self.mode=mode; self.hidden_dim=hidden_dim
        self.gate_dim=gate_dim; self.blocks=blocks; self.branch_width=branch_width
        self.stem=nn.Linear(d,hidden_dim)
        self.br=SubspaceBranch(d, branch_width=branch_width)
        self.bc=SubspaceBranch(d, branch_width=branch_width)
        self.head=AllocationHead(hidden_dim, 32, blocks,
                                 include_beta=(mode != "prebackbone"))
        if mode == "uniform_depth" and self.head.beta is not None:
            # Keep the beta-head interface in the state dict for protocol
            # traceability, but make the fixed-depth control genuinely
            # non-learnable rather than carrying dead trainable parameters.
            for parameter in self.head.beta.parameters():
                parameter.requires_grad_(False)
        self.modulation=LayerwiseModulation(hidden_dim, gate_dim, blocks)
        self.backbone=SwiGLUBackbone(hidden_dim,gate_dim,blocks)
        self.out=nn.Linear(hidden_dim,m)
        self.supervise_int=supervise_int; self.supervise_alloc=supervise_alloc
        self._last_diagnostics = None

    def _features(self, x, beta_override=None):
        P=self.P.to(device=x.device, dtype=x.dtype)
        xr=x@P.T
        xc=x@(torch.eye(self.d,device=x.device,dtype=x.dtype)-P).T
        zr=self.br(xr); zc=self.bc(xc)
        er,ep=orthogonal_embeddings(zr,zc)
        h0=self.stem(x)
        rho,pi,beta=self.head(h0)
        if self.mode == "uniform_depth":
            beta_used=torch.full_like(beta, 1.0 / self.blocks)
        elif self.mode == "prebackbone":
            beta_used=None
        else:
            beta_used=beta if beta_override is None else beta_override.to(beta)
        return h0, rho, pi, beta, beta_used, er, ep

    def forward(self, x, return_aux=False, return_layerwise_aux=False,
                return_diagnostics=False, beta_override=None):
        h0, rho, pi, beta, beta_used, er, ep = self._features(x, beta_override)
        if self.mode == "prebackbone":
            h = self.backbone(h0 + auxiliary_injection(rho,pi,er,ep))
            modulation = None
            diagnostics = None
        else:
            modulation = self.modulation(rho, pi, beta_used, er, ep)
            if return_diagnostics:
                h, diagnostics = self.backbone(h0, modulation,
                                               return_diagnostics=True)
            else:
                h = self.backbone(h0, modulation)
                diagnostics = None
        y=self.out(h)
        self._last_diagnostics = {"rho": rho, "pi": pi, "beta": beta,
                                  "beta_used": beta_used, "er": er, "ep": ep,
                                  "modulation": modulation,
                                  "backbone": diagnostics}
        if return_layerwise_aux:
            # Expose the beta actually used by the backbone.  For
            # UniformDepth this is the protocol-fixed simplex point rather
            # than the retained (frozen) interface head output.
            return y, rho, pi, beta_used
        # Keep the original three-item return_aux contract for existing
        # training/evaluation callers; beta is available in _last_diagnostics
        # and through return_layerwise_aux.
        return (y, rho, pi) if return_aux else y


class GANRPred(GeometryAdaptiveNonlinearRepresentation):
    def __init__(self, d, m, projector, **kwargs):
        super().__init__(d, m, projector, supervise_int=False,
                         supervise_alloc=False, **kwargs)


class GANRInt(GeometryAdaptiveNonlinearRepresentation):
    def __init__(self, d, m, projector, **kwargs):
        super().__init__(d, m, projector, supervise_int=True,
                         supervise_alloc=False, **kwargs)


class GANRAlloc(GeometryAdaptiveNonlinearRepresentation):
    def __init__(self, d, m, projector, **kwargs):
        super().__init__(d, m, projector, supervise_int=False,
                         supervise_alloc=True, **kwargs)


class GANRUniformDepth(GeometryAdaptiveNonlinearRepresentation):
    def __init__(self, d, m, projector, **kwargs):
        super().__init__(d, m, projector, mode="uniform_depth",
                         supervise_int=True, supervise_alloc=True, **kwargs)


class GANRPreBackbone(GeometryAdaptiveNonlinearRepresentation):
    def __init__(self, d, m, projector, **kwargs):
        super().__init__(d, m, projector, mode="prebackbone",
                         supervise_int=True, supervise_alloc=True, **kwargs)


GANAR=GeometryAdaptiveNonlinearRepresentation
