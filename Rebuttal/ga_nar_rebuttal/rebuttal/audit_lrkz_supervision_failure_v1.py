"""Read-only diagnosis of the matched local-supervision experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.local_physics_attribution import (
    ExactLocalAnchorAdapter, load_assets,
)


def distribution(values):
    array = np.asarray(values, dtype=float)
    return {"mean": float(array.mean()), "sd": float(array.std()),
            "min": float(array.min()), "max": float(array.max())}


def nearest_center_distance(points, centers):
    points = np.asarray(points, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    norms = np.sum(centers * centers, axis=1)
    nearest = []
    for start in range(0, len(points), 256):
        batch = points[start:start+256]
        squared = (np.sum(batch * batch, axis=1, keepdims=True) + norms[None] -
                   2 * batch @ centers.T)
        nearest.extend(np.sqrt(np.maximum(squared.min(axis=1), 0) / points.shape[1]))
    return distribution(nearest)


def gradient_measure(model, x, y, xg, rho, pi):
    shared = model.geometry.shared[0].weight
    pred = model(x)
    pred_loss = 1000.0 * (pred-y).square().mean()
    pred_gradient = torch.autograd.grad(pred_loss, shared, retain_graph=False)[0].flatten()
    model(xg)
    out = model.last
    rho_loss = (out["rho"]-rho).square().mean()
    pi_loss = 1.0 - torch.sqrt(out["pi"] * pi).sum(dim=-1).mean()
    auxiliary = rho_loss + pi_loss
    aux_gradient = torch.autograd.grad(auxiliary, shared)[0].flatten()
    cosine = torch.dot(pred_gradient, aux_gradient) / (
        pred_gradient.norm() * aux_gradient.norm() + 1e-30)
    return {"prediction_loss": float(pred_loss.detach()),
            "rho_loss": float(rho_loss.detach()),
            "pi_loss": float(pi_loss.detach()),
            "prediction_gradient_l2": float(pred_gradient.norm().detach()),
            "aux_gradient_l2": float(aux_gradient.norm().detach()),
            "shared_gradient_cosine": float(cosine.detach())}


def audit(root: Path, system: str, activation="relu", run_root=None):
    newer = root / "Rebuttal/ga_nar_rebuttal/rebuttal_runs/LRKZ_MATCHED_LOCAL_SUPERVISION_V1"
    earlier = root / "ganar_lw_exact_local_attribution"
    folder = Path(run_root) if run_root else (earlier if system == "ieee118_acpf" else newer)
    seeds = tuple(range(6)) if system == "kuramoto64" and activation == "relu" else (0, 1, 2)
    data, raw, xg, rho, pi, projector, gtrain, gval, _anchor, _checkpoint, bank_path = load_assets(
        system, activation, seeds[0])
    with np.load(bank_path, allow_pickle=False) as bank:
        scores = bank["response_scores"]
        totals = scores.sum(axis=-1).mean(axis=1)
        local_total = totals[0]
        projector_rho = local_total / (local_total + local_total.mean())
        center_indices = bank["center_indices"]
    if not np.isin(center_indices, data.train).all():
        raise ValueError("geometry centers include nontraining solution inputs")
    output = {
        "system": system,
        "activation": activation,
        "input_dim": int(data.x.shape[1]),
        "output_dim": int(data.y.shape[1]),
        "solution_counts": {"train": int(len(data.train)),
                            "validation": int(len(data.validation_outer)),
                            "test": int(len(data.test))},
        "geometry_counts": {"train": int(len(gtrain)), "heldout": int(len(gval))},
        "target_distribution": {"rho": distribution(rho),
                                "pi_dominant": distribution(pi[:, 0])},
        "projector_zero_rho_minus_average_rmse": float(np.mean(
            (projector_rho-rho)**2)**.5),
        "nearest_training_center_distance_per_sqrt_input_dim": {
            "geometry_heldout": nearest_center_distance(xg[gval], xg[gtrain]),
            "solution_validation": nearest_center_distance(
                data.x[data.validation_outer], xg[gtrain])},
        "seeds": {},
    }
    for seed in seeds:
        data, raw, xg, rho, pi, projector, gtrain, gval, anchor, _checkpoint, _bank = load_assets(
            system, activation, seed)
        xval = torch.as_tensor(data.x[data.validation_outer], dtype=torch.float32)
        yval = torch.as_tensor(data.y[data.validation_outer], dtype=torch.float32)
        xtrain = torch.as_tensor(data.x[data.train[:256]], dtype=torch.float32)
        ytrain = torch.as_tensor(data.y[data.train[:256]], dtype=torch.float32)
        xgeometry = torch.as_tensor(xg[gtrain[:256]], dtype=torch.float32)
        rgeometry = torch.as_tensor(rho[gtrain[:256]], dtype=torch.float32)
        pgeometry = torch.as_tensor(pi[gtrain[:256]], dtype=torch.float32)
        seed_result = {}
        for variant in ("physical", "prediction_only"):
            checkpoint_path = folder / system / activation / variant / str(seed) / "checkpoint.pt"
            metric_path = checkpoint_path.with_name("metrics.json")
            metric = json.loads(metric_path.read_text())
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["state_dict"]
            model = ExactLocalAnchorAdapter(
                anchor, projector, scale=metric.get("modulation_scale", 0.15),
                learnable_layer_gain=metric.get("learnable_layer_gain", False)).float().eval()
            model.load_state_dict(state, strict=True)
            torch.set_num_threads(1)
            with torch.no_grad():
                prediction = model(xval)
                rho_hat = model.last["rho"].numpy()
                pi_hat = model.last["pi"][:, 0].numpy()
                modulation = (model.last["modulation_rms"] /
                              model.last["gate_rms"]).numpy().tolist()
                base = model.anchor(xval)
                error = base-yval
                correction = prediction-base
                cross = 2*(error*correction).mean()
                quadratic = correction.square().mean()
                base_mse = error.square().mean()
                corrected_mse = (prediction-yval).square().mean()
                if abs(float(base_mse+cross+quadratic-corrected_mse)) > 1e-7:
                    raise ValueError("validation error decomposition failed")
                if variant == "physical":
                    xheld = torch.as_tensor(xg[gval], dtype=torch.float32)
                    yheld = torch.as_tensor(data.y[center_indices[gval]], dtype=torch.float32)
                    natural_held = model(xheld)
                    rho_mean = torch.full((len(gval),), float(rho[gtrain].mean()))
                    pi_mean = torch.as_tensor(pi[gtrain].mean(axis=0), dtype=torch.float32)
                    pi_mean = pi_mean.expand(len(gval), 2)
                    mean_held = model(xheld, rho_override=rho_mean, pi_override=pi_mean)
                    exact_rho = torch.as_tensor(rho[gval], dtype=torch.float32)
                    exact_pi = torch.as_tensor(pi[gval], dtype=torch.float32)
                    oracle_held = model(xheld, rho_override=exact_rho,
                                        pi_override=exact_pi)
                    oracle_rho_held = model(xheld, rho_override=exact_rho,
                                            pi_override=pi_mean)
                    oracle_pi_held = model(xheld, rho_override=rho_mean,
                                           pi_override=exact_pi)
                    heldout_interventions = {
                        "predicted": float((natural_held-yheld).square().mean()),
                        "physical_mean": float((mean_held-yheld).square().mean()),
                        "oracle_rho_pi": float((oracle_held-yheld).square().mean()),
                        "oracle_rho_only": float((oracle_rho_held-yheld).square().mean()),
                        "oracle_pi_only": float((oracle_pi_held-yheld).square().mean()),
                    }
            seed_result[variant] = {
                "validation_mse": float(corrected_mse),
                "anchor_validation_mse": float(base_mse),
                "correction_cross_term": float(cross),
                "correction_quadratic_term": float(quadratic),
                "rho_output": distribution(rho_hat),
                "pi_dominant_output": distribution(pi_hat),
                "four_gate_modulation_rms_ratio": modulation,
                "gradient": gradient_measure(model, xtrain, ytrain, xgeometry,
                                             rgeometry, pgeometry),
            }
            if variant == "physical":
                seed_result[variant]["heldout_exact_descriptor_intervention"] = heldout_interventions
        output["seeds"][str(seed)] = seed_result
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--system", choices=("kuramoto64", "ieee118_acpf",
                                              "nonlinear_heat_fem"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--activation", default="relu")
    parser.add_argument("--run-root", type=Path, default=None)
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.system, args.activation,
                   args.run_root.resolve() if args.run_root else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(args.system, result["solution_counts"],
          result["projector_zero_rho_minus_average_rmse"])


if __name__ == "__main__":
    main()
