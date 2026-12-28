"""Exact-trace local-target attribution with an active layer-wise anchor path."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import load_independent_dataset
from .models.baselines import MatchedActivation, MatchedSwiGLU
from .models.layerwise_ganar import GeometryEncoder
from .physics_torch_powerflow import PowerFlowTorchResidual
from .physics_torch_kuramoto import KuramotoTorchResidual
from .physics_torch import HeatFEMTorchResidual
from .training.trainer import order_for, seed_everything


VARIANTS = ("physical", "prediction_only", "shuffled", "uniform", "physical_mean")
EXACT_ROOT = Path("Rebuttal/ga_nar_rebuttal/rebuttal_runs/LRKZ_EXACT_TRACE_TARGETS_V97")


class ExactLocalAnchorAdapter(nn.Module):
    """Freeze the anchor and modulate its four actual activation gates."""

    def __init__(self, anchor: nn.Module, projector: np.ndarray, scale: float = 0.15,
                 learnable_layer_gain: bool = False,
                 centered_intensity_gain: float = 0.0,
                 descriptor_input: str = "shared"):
        super().__init__()
        self.anchor = anchor
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(False)
        d = projector.shape[0]
        self.register_buffer("projector", torch.as_tensor(projector, dtype=torch.float32))
        self.geometry = GeometryEncoder(d, 32)
        if descriptor_input not in {"shared", "dominant", "anchor_state",
                                    "raw_input"}:
            raise ValueError(f"unknown descriptor input: {descriptor_input}")
        self.descriptor_input = descriptor_input
        self.head_encoder = (nn.Sequential(nn.Linear(anchor.output.out_features, 64),
                                           nn.SiLU())
                             if descriptor_input == "anchor_state" else None)
        head_width = (32 if descriptor_input == "dominant" else
                      d if descriptor_input == "raw_input" else 64)
        self.rho_head = nn.Linear(head_width, 1)
        self.pi_head = nn.Linear(head_width, 2)
        self.beta_head = nn.Linear(64, 4)
        self.projections = nn.ModuleList([nn.Linear(64, 256, bias=False) for _ in range(4)])
        self.scale = float(scale)
        self.centered_intensity_gain = float(centered_intensity_gain)
        if learnable_layer_gain:
            self.layer_log_gain = nn.Parameter(torch.zeros(4))
        self.last = None
        nn.init.zeros_(self.rho_head.weight)
        nn.init.zeros_(self.rho_head.bias)
        nn.init.zeros_(self.pi_head.weight)
        nn.init.zeros_(self.pi_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)

    def forward(self, x, rho_override=None, pi_override=None):
        p = self.projector.to(x)
        er, ec, eg = self.geometry(x @ p, x @ (torch.eye(len(p), device=x.device, dtype=x.dtype) - p))
        if self.descriptor_input == "anchor_state":
            head_features = self.head_encoder(self.anchor(x))
        elif self.descriptor_input == "raw_input":
            head_features = x
        else:
            head_features = er if self.descriptor_input == "dominant" else eg
        rho = torch.sigmoid(self.rho_head(head_features)).squeeze(-1)
        pi = torch.softmax(self.pi_head(head_features), dim=-1)
        beta = torch.softmax(self.beta_head(eg), dim=-1)
        actual_rho = rho if rho_override is None else rho_override.to(rho)
        actual_pi = pi if pi_override is None else pi_override.to(pi)
        gate_rho = (0.5 + 0.5*torch.tanh(self.centered_intensity_gain*(actual_rho-0.5))
                    if self.centered_intensity_gain else actual_rho)
        h = self.anchor.stem(x)
        mod_rms = []
        gate_rms = []
        for i, (block, projection) in enumerate(zip(self.anchor.blocks, self.projections)):
            weighted = torch.cat((torch.sqrt(actual_pi[:, :1]) * er,
                                  torch.sqrt(actual_pi[:, 1:]) * ec), dim=-1)
            if isinstance(self.anchor, MatchedSwiGLU):
                gate, value = block.base_terms(h)
            else:
                gate = block[0](self.anchor.norms[i](h))
            raw = projection(weighted)
            normalized = raw / torch.sqrt(raw.square().mean(dim=-1, keepdim=True) + 1e-6)
            layer_gain = ((2 * torch.tanh(self.layer_log_gain[i])).exp()
                          if hasattr(self, "layer_log_gain") else 1.0)
            modulation = (self.scale * layer_gain * gate_rho *
                          torch.sqrt(beta[:, i]))[:, None] * normalized
            if isinstance(self.anchor, MatchedSwiGLU):
                h = block.update(h, gate + modulation, value)
            else:
                h = h + block[2](block[1](gate + modulation))
            mod_rms.append(modulation.square().mean().sqrt())
            gate_rms.append(gate.square().mean().sqrt())
        self.last = {"rho": rho, "pi": pi, "beta": beta,
                     "gate_rho": gate_rho,
                     "modulation_rms": torch.stack(mod_rms), "gate_rms": torch.stack(gate_rms)}
        return self.anchor.output(h)


class CompactLocalAnchorAdapter(nn.Module):
    """Four active gates with two geometry-aligned directions per layer."""

    def __init__(self, anchor: nn.Module, projector: np.ndarray,
                 scale: float = 0.15):
        super().__init__()
        self.anchor = anchor
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(False)
        d = projector.shape[0]
        self.register_buffer("projector", torch.as_tensor(projector, dtype=torch.float32))
        self.geometry = GeometryEncoder(d, 16)
        self.rho_head = nn.Linear(32, 1)
        self.pi_head = nn.Linear(32, 2)
        self.beta_head = nn.Linear(32, 4)
        self.dominant = nn.Parameter(torch.randn(4, 256) * 0.02)
        self.complement = nn.Parameter(torch.randn(4, 256) * 0.02)
        self.layer_log_gain = nn.Parameter(torch.zeros(4))
        self.scale = float(scale)
        self.last = None
        for head in (self.rho_head, self.pi_head, self.beta_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x, rho_override=None, pi_override=None):
        p = self.projector.to(x)
        er, ec, eg = self.geometry(x @ p, x @ (torch.eye(len(p), device=x.device,
                                                       dtype=x.dtype)-p))
        rho = torch.sigmoid(self.rho_head(eg)).squeeze(-1)
        pi = torch.softmax(self.pi_head(eg), dim=-1)
        beta = torch.softmax(self.beta_head(eg), dim=-1)
        used_rho = rho if rho_override is None else rho_override.to(rho)
        used_pi = pi if pi_override is None else pi_override.to(pi)
        h = self.anchor.stem(x)
        modulation_rms = []
        gate_rms = []
        for layer, block in enumerate(self.anchor.blocks):
            dominant = self.dominant[layer]
            dominant = dominant / torch.sqrt(dominant.square().mean()+1e-8)
            complement = self.complement[layer]
            complement = complement-(complement*dominant).mean()*dominant
            complement = complement / torch.sqrt(complement.square().mean()+1e-8)
            direction = (torch.sqrt(used_pi[:, :1])*dominant +
                         torch.sqrt(used_pi[:, 1:])*complement)
            if isinstance(self.anchor, MatchedSwiGLU):
                gate, value = block.base_terms(h)
            else:
                gate = block[0](self.anchor.norms[layer](h))
            gain = (2*torch.tanh(self.layer_log_gain[layer])).exp()
            modulation = (self.scale*gain*used_rho*
                          torch.sqrt(beta[:, layer]))[:, None]*direction
            if isinstance(self.anchor, MatchedSwiGLU):
                h = block.update(h, gate+modulation, value)
            else:
                h = h+block[2](block[1](gate+modulation))
            modulation_rms.append(modulation.square().mean().sqrt())
            gate_rms.append(gate.square().mean().sqrt())
        self.last = {"rho":rho,"pi":pi,"beta":beta,
                     "modulation_rms":torch.stack(modulation_rms),
                     "gate_rms":torch.stack(gate_rms)}
        return self.anchor.output(h)


def load_assets(system, activation, seed, target_bank=None):
    data = load_independent_dataset(system)
    raw = np.load(Path("data_store/processed") / system / "dataset.npz")
    bank_path = Path(target_bank) if target_bank else EXACT_ROOT / system / "targets.npz"
    bank = np.load(bank_path, allow_pickle=False)
    q = bank["centers"]
    xg = (q - raw["q_mean"]) / raw["q_scale"]
    rho = bank["rho"]
    pi = bank["pi"]
    if pi.ndim == 3:
        pi = pi[0]
    projector = bank["projectors"][0] if "projectors" in bank else bank["projector"]
    if (not np.isin(bank["center_indices"], data.train).all() or
            not np.array_equal(raw["q"][bank["center_indices"]], q)):
        raise ValueError("descriptor bank must contain original training inputs only")
    n = len(rho)
    geo_train = np.arange(n)[np.arange(n) % 4 != 0]
    geo_val = np.arange(n)[np.arange(n) % 4 == 0]
    if activation == "swiglu":
        anchor = MatchedSwiGLU(data.x.shape[1], data.y.shape[1])
    else:
        anchor = MatchedActivation(data.x.shape[1], data.y.shape[1], activation)
    checkpoint = Path("ganar_lw_independent/results") / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
    if not checkpoint.exists():
        checkpoint = (Path("ganar_lw_independent/results") / system / "physical_local" /
                      f"pm_{activation}" / str(seed) / "checkpoint.pt")
    anchor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"])
    return data, raw, xg, rho, pi, projector, geo_train, geo_val, anchor, checkpoint, bank_path


def descriptor_losses(outputs, rho_target, pi_target, rho_sd, pi_sd, mode):
    if mode == "raw":
        rho_loss = (outputs["rho"] - rho_target).square().mean()
        pi_loss = 1.0 - torch.sqrt(outputs["pi"] * pi_target).sum(dim=-1).mean()
    elif mode == "variance_normalized":
        rho_loss = ((outputs["rho"] - rho_target) / rho_sd).square().mean()
        pi_loss = ((outputs["pi"][:, 0] - pi_target[:, 0]) / pi_sd).square().mean()
    else:
        raise ValueError(f"unknown auxiliary loss mode: {mode}")
    return rho_loss, pi_loss


def train(system, activation, variant, seed, epochs, output_root, evaluate_test=False,
          aux_weight=1.0, prediction_scale=1000.0,
          aux_loss_mode="raw", learnable_layer_gain=False,
          solution_labels=None, adapter_kind="full", target_bank=None,
          modulation_scale=0.15, centered_intensity_gain=0.0,
          descriptor_input="shared", rho_aux_weight=1.0,
          pi_aux_weight=1.0):
    if variant not in VARIANTS:
        raise ValueError(variant)
    seed_everything(seed)
    torch.set_num_threads(1)
    data, raw, xg, rho, pi, projector, geo_train, geo_val, anchor, checkpoint, bank_path = load_assets(
        system, activation, seed, target_bank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rho_train = rho[geo_train].copy()
    pi_train = pi[geo_train].copy()
    if aux_loss_mode not in {"raw", "variance_normalized"}:
        raise ValueError(f"unknown auxiliary loss mode: {aux_loss_mode}")
    if rho_aux_weight <= 0 or pi_aux_weight <= 0:
        raise ValueError("both descriptor heads require positive auxiliary weights")
    if adapter_kind == "full":
        model = ExactLocalAnchorAdapter(anchor, projector, scale=modulation_scale,
                                        learnable_layer_gain=learnable_layer_gain,
                                        centered_intensity_gain=centered_intensity_gain,
                                        descriptor_input=descriptor_input)
    elif adapter_kind == "compact":
        model = CompactLocalAnchorAdapter(anchor, projector, scale=modulation_scale)
    else:
        raise ValueError(f"unknown adapter kind: {adapter_kind}")
    model = model.to(device).float()
    permutation_hash = None
    if variant == "shuffled":
        permutation = np.random.default_rng(20261118 + seed).permutation(len(geo_train))
        rho_train = rho_train[permutation]
        pi_train = pi_train[permutation]
        permutation_hash = hashlib.sha256(np.ascontiguousarray(permutation).view(np.uint8)).hexdigest()
    elif variant == "uniform":
        rho_train[:] = rho_train.mean()
        pi_train[:] = 0.5
    elif variant == "physical_mean":
        rho_train[:] = rho_train.mean()
        pi_train[:] = pi_train.mean(axis=0)
    solution_ids = data.train if solution_labels is None else data.train[:solution_labels]
    xt = torch.as_tensor(data.x[solution_ids], dtype=torch.float32, device=device)
    yt = torch.as_tensor(data.y[solution_ids], dtype=torch.float32, device=device)
    xgt = torch.as_tensor(xg[geo_train], dtype=torch.float32, device=device)
    rt = torch.as_tensor(rho_train, dtype=torch.float32, device=device)
    pt = torch.as_tensor(pi_train, dtype=torch.float32, device=device)
    rho_target_sd = (float(max(rho[geo_train].std(), 1e-3))
                     if variant != "prediction_only" else 1.0)
    pi_target_sd = (float(max(pi[geo_train, 0].std(), 1e-3))
                    if variant != "prediction_only" else 1.0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    batch_size = 256
    steps = int(np.ceil(len(xt) / batch_size))
    for epoch in range(epochs):
        model.train()
        pred_order = order_for(seed, epoch, len(xt), "exact_local_pred")
        geo_order = order_for(seed, epoch, len(xgt), "exact_local_geo")
        for step in range(steps):
            ids = pred_order[step * batch_size:(step + 1) * batch_size]
            gids = geo_order[(np.arange(len(ids)) + step * batch_size) % len(xgt)]
            pred = model(xt[ids])
            loss = prediction_scale * (pred - yt[ids]).square().mean()
            if variant != "prediction_only":
                model(xgt[gids])
                aux = model.last
                rho_loss, pi_loss = descriptor_losses(
                    aux, rt[gids], pt[gids], rho_target_sd, pi_target_sd,
                    aux_loss_mode)
                loss = loss + aux_weight * (rho_aux_weight * rho_loss +
                                           pi_aux_weight * pi_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        xv = torch.as_tensor(data.x[data.validation_outer], dtype=torch.float32, device=device)
        yv = torch.as_tensor(data.y[data.validation_outer], dtype=torch.float32, device=device)
        val_mse = float((model(xv) - yv).square().mean().cpu())
        model(torch.as_tensor(xg[geo_val], dtype=torch.float32, device=device))
        aux = model.last
        held_rho = aux["rho"].cpu().numpy()
        held_pi = aux["pi"].cpu().numpy()
        mod_ratio = (aux["modulation_rms"] / aux["gate_rms"]).cpu().numpy().tolist()
    row = {"protocol": "exact-local-layerwise-attribution-v1", "system": system,
           "activation": activation, "variant": variant, "seed": seed, "epochs": epochs,
           "aux_weight": float(aux_weight),
           "rho_aux_weight": float(rho_aux_weight),
           "pi_aux_weight": float(pi_aux_weight),
           "prediction_scale": float(prediction_scale),
           "aux_loss_mode": aux_loss_mode,
           "learnable_layer_gain": bool(learnable_layer_gain),
           "adapter_kind":adapter_kind,
           "modulation_scale":float(modulation_scale),
           "centered_intensity_gain":float(centered_intensity_gain),
           "descriptor_input":descriptor_input,
           "solution_label_count": int(len(solution_ids)),
           "val_mse": val_mse, "rho_rmse_heldout": float(np.mean((held_rho-rho[geo_val])**2)**.5),
           "pi_rmse_heldout": float(np.mean((held_pi-pi[geo_val])**2)**.5),
           "rho_constant_rmse_heldout": float(np.mean((rho[geo_val]-rho[geo_train].mean())**2)**.5),
           "pi_constant_rmse_heldout": float(np.mean((pi[geo_val]-pi[geo_train].mean(axis=0))**2)**.5),
           "modulation_gate_rms_ratio": mod_ratio, "target_permutation_sha256": permutation_hash,
           "geometry_train_count": int(len(geo_train)), "geometry_heldout_count": int(len(geo_val)),
           "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "projector_sha256": hashlib.sha256(np.ascontiguousarray(projector).view(np.uint8)).hexdigest(),
           "source_sha256": {"bank": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
                             "anchor": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}}
    model.zero_grad(set_to_none=True)
    gradient_prediction = model(xv[:min(32, len(xv))])
    (gradient_prediction - yv[:len(gradient_prediction)]).square().mean().backward()
    row["prediction_loss_head_gradient_l2"] = {
        name: float(getattr(model, name).weight.grad.norm().detach().cpu())
        for name in ("rho_head", "pi_head")
    }
    model.zero_grad(set_to_none=True)
    row["heldout_output_sd"] = {"rho": float(held_rho.std()),
                                "pi_dominant": float(held_pi[:, 0].std())}
    if evaluate_test:
        xtest = torch.as_tensor(data.x[data.test], dtype=torch.float32, device=device)
        ytest = torch.as_tensor(data.y[data.test], dtype=torch.float32, device=device)
        with torch.no_grad():
            natural = model(xtest)
            natural_rho = model.last["rho"].detach()
            natural_pi = model.last["pi"].detach()
            shuffled = model(xtest, rho_override=natural_rho.roll(1, dims=0),
                             pi_override=natural_pi.roll(1, dims=0))
            uniform = model(xtest, rho_override=torch.full_like(natural_rho, float(rho[geo_train].mean())),
                            pi_override=torch.full_like(natural_pi, 0.5))
            row["test_mse"] = float((natural-ytest).square().mean().cpu())
            row["test_output_sd"] = {
                "rho": float(natural_rho.std(unbiased=False).cpu()),
                "pi_dominant": float(natural_pi[:, 0].std(unbiased=False).cpu()),
            }
            row["test_mse_shuffled_intervention"] = float((shuffled-ytest).square().mean().cpu())
            row["test_mse_uniform_intervention"] = float((uniform-ytest).square().mean().cpu())
            row["prediction_rms_change_shuffled"] = float((shuffled-natural).square().mean().sqrt().cpu())
            row["prediction_rms_change_uniform"] = float((uniform-natural).square().mean().sqrt().cpu())
            residual_cls = {"ieee118_acpf": PowerFlowTorchResidual,
                            "kuramoto64": KuramotoTorchResidual,
                            "nonlinear_heat_fem": HeatFEMTorchResidual}[system]
            residual_fn = residual_cls(raw["z_mean"], raw["z_scale"])
            qtest = torch.as_tensor(raw["q"][data.test], dtype=torch.float32, device=device)
            for name, pred in (("natural", natural), ("shuffled", shuffled), ("uniform", uniform)):
                square_sum = 0.0
                count = 0
                for start in range(0, len(pred), 16):
                    residual = residual_fn(pred[start:start+16], qtest[start:start+16])
                    square_sum += float(residual.square().sum().cpu())
                    count += residual.numel()
                row[f"test_residual_{name}"] = (square_sum / count) ** .5
    out = Path(output_root) / system / activation / variant / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "row": row}, out / "checkpoint.pt")
    (out / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", default="ieee118_acpf")
    parser.add_argument("--activation", default="relu")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--output-root", default="ganar_lw_exact_local_attribution")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--aux-weight", type=float, default=1.0)
    parser.add_argument("--prediction-scale", type=float, default=1000.0)
    parser.add_argument("--aux-loss-mode", choices=("raw", "variance_normalized"),
                        default="raw")
    parser.add_argument("--learnable-layer-gain", action="store_true")
    parser.add_argument("--solution-labels", type=int, default=None)
    parser.add_argument("--adapter-kind", choices=("full", "compact"), default="full")
    parser.add_argument("--target-bank", type=Path, default=None)
    parser.add_argument("--modulation-scale", type=float, default=0.15)
    parser.add_argument("--centered-intensity-gain", type=float, default=0.0)
    parser.add_argument("--descriptor-input", choices=("shared", "dominant",
                                                       "anchor_state", "raw_input"),
                        default="shared")
    parser.add_argument("--rho-aux-weight", type=float, default=1.0)
    parser.add_argument("--pi-aux-weight", type=float, default=1.0)
    args = parser.parse_args()
    print(json.dumps(train(args.system, args.activation, args.variant, args.seed,
                           args.epochs, args.output_root, args.evaluate_test,
                           args.aux_weight, args.prediction_scale,
                           args.aux_loss_mode, args.learnable_layer_gain,
                           args.solution_labels, args.adapter_kind,
                           args.target_bank, args.modulation_scale,
                           args.centered_intensity_gain,
                           args.descriptor_input, args.rho_aux_weight,
                           args.pi_aux_weight), indent=2), flush=True)


if __name__ == "__main__":
    main()
