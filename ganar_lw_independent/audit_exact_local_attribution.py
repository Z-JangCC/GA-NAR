"""Replay frozen checkpoints with marginal-preserving local interventions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .local_physics_attribution import ExactLocalAnchorAdapter, load_assets
from .physics_torch_powerflow import PowerFlowTorchResidual


def replay(row, root):
    data, raw, _xg, rho, pi, projector, geo_train, _geo_val, anchor, _checkpoint, _bank = load_assets(
        row["system"], row["activation"], row["seed"])
    model = ExactLocalAnchorAdapter(anchor, projector).double().eval()
    path = root / row["system"] / row["activation"] / row["variant"] / str(row["seed"]) / "checkpoint.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    x = torch.as_tensor(data.x[data.test], dtype=torch.float64, device=device)
    y = torch.as_tensor(data.y[data.test], dtype=torch.float64, device=device)
    q = torch.as_tensor(raw["q"][data.test], dtype=torch.float64, device=device)
    residual_fn = PowerFlowTorchResidual(raw["z_mean"], raw["z_scale"])
    with torch.no_grad():
        natural = model(x)
        rho_hat = model.last["rho"].clone()
        pi_hat = model.last["pi"].clone()
        mean_rho = torch.full_like(rho_hat, float(rho[geo_train].mean()))
        mean_pi = torch.as_tensor(pi[geo_train].mean(axis=0), dtype=x.dtype,
                                  device=device).expand_as(pi_hat)
        predictions = {
            "natural": natural,
            "rho_shuffled": model(x, rho_override=rho_hat.roll(1, dims=0)),
            "pi_shuffled": model(x, pi_override=pi_hat.roll(1, dims=0)),
            "rho_pi_shuffled": model(x, rho_override=rho_hat.roll(1, dims=0),
                                     pi_override=pi_hat.roll(1, dims=0)),
            "physical_mean": model(x, rho_override=mean_rho, pi_override=mean_pi),
            "uniform": model(x, rho_override=mean_rho,
                             pi_override=torch.full_like(pi_hat, 0.5)),
        }
        results = {}
        for label, pred in predictions.items():
            residual = residual_fn(pred, q)
            results[label] = {
                "mse": float((pred-y).square().mean().cpu()),
                "residual_rms": float(residual.square().mean().sqrt().cpu()),
                "prediction_change_rms": float((pred-natural).square().mean().sqrt().cpu()),
            }
        results["descriptor_distribution"] = {
            "rho_mean": float(rho_hat.mean().cpu()),
            "rho_sd": float(rho_hat.std().cpu()),
            "pi_dominant_mean": float(pi_hat[:, 0].mean().cpu()),
            "pi_dominant_sd": float(pi_hat[:, 0].std().cpu()),
            "train_target_rho_mean": float(rho[geo_train].mean()),
            "train_target_rho_sd": float(rho[geo_train].std()),
            "train_target_pi_dominant_mean": float(pi[geo_train, 0].mean()),
            "train_target_pi_dominant_sd": float(pi[geo_train, 0].std()),
        }
    return {"variant": row["variant"], "seed": row["seed"], "interventions": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("ganar_lw_exact_local_attribution"))
    args = parser.parse_args()
    rows = [json.loads(path.read_text())
            for path in sorted(args.root.glob("ieee118_acpf/relu/*/*/metrics.json"))]
    results = [replay(row, args.root) for row in rows]
    (args.root / "frozen_interventions.json").write_text(json.dumps(results, indent=2) + "\n")
    for item in results:
        d = item["interventions"]
        print(item["variant"], item["seed"],
              "mse", d["natural"]["mse"], d["rho_shuffled"]["mse"],
              d["pi_shuffled"]["mse"], d["physical_mean"]["mse"],
              "rho/pi sd", d["descriptor_distribution"]["rho_sd"],
              d["descriptor_distribution"]["pi_dominant_sd"])


if __name__ == "__main__":
    main()
