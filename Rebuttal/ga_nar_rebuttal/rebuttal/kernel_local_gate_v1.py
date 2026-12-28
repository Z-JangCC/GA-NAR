"""Matched gate adapter whose only operating-point signal is physical rho/pi."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ganar_lw_independent.models.baselines import MatchedActivation


def feature_basis(projector: np.ndarray, system: str) -> tuple[np.ndarray, bool]:
    values, vectors = np.linalg.eigh(projector)
    basis = vectors[:, values > .5]
    if system == "kuramoto64":
        return basis, True
    return basis, False


def transformed_features(x: np.ndarray, basis: np.ndarray,
                         absolute: bool) -> np.ndarray:
    projected = np.asarray(x) @ basis
    return np.c_[projected, np.abs(projected)] if absolute else projected


def fit_physical_kernel(x_geometry: np.ndarray, rho: np.ndarray,
                        pi: np.ndarray, train: np.ndarray, validation: np.ndarray,
                        basis: np.ndarray, absolute: bool) -> dict:
    from scipy.linalg import cho_factor, cho_solve
    from scipy.spatial.distance import cdist

    features = transformed_features(x_geometry, basis, absolute)
    mean = features[train].mean(axis=0)
    scale = np.maximum(features[train].std(axis=0), 1e-8)
    features = (features-mean)/scale
    y = np.stack((rho, pi[:, 0]), axis=1)
    target_mean = y[train].mean(axis=0)
    target_scale = np.maximum(y[train].std(axis=0), 1e-8)
    distance = cdist(features[train], features[train], "sqeuclidean")
    positive = distance[distance > 0]
    median = float(np.median(positive)) if len(positive) else 1.0
    val_distance = cdist(features[validation], features[train], "sqeuclidean")
    best = None
    for multiplier in (.1, .5, 1.0, 2.0, 4.0, 8.0):
        gamma = multiplier/median
        k = np.exp(-gamma*distance)
        kv = np.exp(-gamma*val_distance)
        for ridge in (1e-4, 1e-3, 1e-2, 1e-1):
            factor = cho_factor(k+ridge*np.eye(len(train)), check_finite=False)
            dual = cho_solve(factor, y[train]-target_mean, check_finite=False)
            prediction = target_mean + kv@dual
            score = float(np.mean(((prediction-y[validation])/target_scale)**2))
            if best is None or score < best[0]:
                best = (score, gamma, ridge, dual)
    assert best is not None
    return {"basis": basis, "absolute": absolute,
            "feature_mean": mean, "feature_scale": scale,
            "centers": features[train], "target_mean": target_mean,
            "dual_physical": best[3], "gamma": best[1], "ridge": best[2],
            "descriptor_val_normalized_mse": best[0],
            "geometry_train_count": len(train), "geometry_val_count": len(validation)}


class KernelLocalGate(nn.Module):
    """Four active gate offsets; no input-dependent path besides rho/pi."""

    def __init__(self, anchor: MatchedActivation, fit: dict,
                 physical: bool, modulation_scale: float,
                 local_gain: float | tuple[float, float]):
        super().__init__()
        self.anchor = anchor
        for parameter in anchor.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("basis", torch.as_tensor(fit["basis"], dtype=torch.float32))
        self.absolute = bool(fit["absolute"])
        for key in ("feature_mean", "feature_scale", "centers", "target_mean"):
            self.register_buffer(key, torch.as_tensor(fit[key], dtype=torch.float32))
        dual = fit["dual_physical"] if physical else np.zeros_like(fit["dual_physical"])
        self.register_buffer("dual", torch.as_tensor(dual, dtype=torch.float32))
        self.gamma = float(fit["gamma"])
        self.modulation_scale = float(modulation_scale)
        gains = ((float(local_gain), float(local_gain)) if np.isscalar(local_gain)
                 else tuple(float(value) for value in local_gain))
        if len(gains) != 2 or min(gains) < 0:
            raise ValueError("rho/pi gain must be a nonnegative pair")
        self.rho_gain, self.pi_gain = gains
        self.dominant = nn.Parameter(torch.randn(4, 256)*.02)
        self.complement = nn.Parameter(torch.randn(4, 256)*.02)
        self.last = None

    def descriptors(self, x: torch.Tensor):
        projected = x @ self.basis.to(x)
        features = (torch.cat((projected, projected.abs()), dim=-1)
                    if self.absolute else projected)
        features = (features-self.feature_mean.to(x))/self.feature_scale.to(x)
        kernel = torch.exp(-self.gamma*torch.cdist(features, self.centers.to(x)).square())
        values = self.target_mean.to(x) + kernel @ self.dual.to(x)
        rho = values[:, 0].clamp(1e-6, 1-1e-6)
        pi0 = values[:, 1].clamp(1e-6, 1-1e-6)
        return rho, torch.stack((pi0, 1-pi0), dim=-1)

    def forward(self, x: torch.Tensor, *, rho_override=None, pi_override=None,
                return_diagnostics: bool = False):
        rho, pi = self.descriptors(x)
        if rho_override is not None:
            rho = rho_override.to(rho)
        if pi_override is not None:
            pi = pi_override.to(pi)
        mean_rho = self.target_mean[0].to(x)
        mean_pi = self.target_mean[1].to(x)
        used_rho = (mean_rho+self.rho_gain*(rho-mean_rho)).clamp(1e-6,1-1e-6)
        used_pi0 = (mean_pi+self.pi_gain*(pi[:,0]-mean_pi)).clamp(1e-6,1-1e-6)
        used_pi = torch.stack((used_pi0,1-used_pi0),dim=-1)
        h = self.anchor.stem(x)
        layer_ratios = []
        for layer, block in enumerate(self.anchor.blocks):
            u = self.dominant[layer]
            u = u/torch.sqrt(u.square().mean()+1e-8)
            v = self.complement[layer]
            v = v-(v*u).mean()*u
            v = v/torch.sqrt(v.square().mean()+1e-8)
            direction = (used_pi[:, :1].sqrt()*u + used_pi[:,1:].sqrt()*v)
            modulation = self.modulation_scale*.5*used_rho[:,None]*direction
            base_gate = block[0](self.anchor.norms[layer](h))
            h = h+block[2](block[1](base_gate+modulation))
            if return_diagnostics:
                ratio = (modulation.square().mean().sqrt() /
                         base_gate.square().mean().sqrt().clamp_min(1e-12))
                layer_ratios.append(ratio)
        output = self.anchor.output(h)
        self.last = {"rho":rho,"pi":pi,"used_rho":used_rho,"used_pi":used_pi,
                     "layer_ratios":torch.stack(layer_ratios) if layer_ratios else None}
        return output
