"""Train/validation-only diagnostics for the operator-level geometry path."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_same_backbone import (
    ROOT, SEEDS, VARIANTS, generic_projector, load_arrays,
    make_model, target_order, sha)
from rebuttal.run_e06_same_backbone_kuramoto import (
    arrays as kuramoto_arrays, model as kuramoto_model,
    permutation as kuramoto_order, random_projector as kuramoto_projector)


def audit(output: Path, *, device: str = "cpu"):
    rows = []
    for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        if system == "kuramoto64":
            arrays, centers, rho_target, pi_target, projector = kuramoto_arrays()
        else:
            arrays, centers, rho_target, pi_target, projector = load_arrays(system)
        val = arrays["val"].astype(int)[:256]
        x_val = torch.as_tensor(((arrays["q"][val] - arrays["q_mean"])
                                 / arrays["q_scale"]).astype(np.float32), device=device)
        x_centers = torch.as_tensor(((centers - arrays["q_mean"])
                                     / arrays["q_scale"]).astype(np.float32), device=device)
        for seed in SEEDS:
            for variant in VARIANTS:
                if system == "kuramoto64":
                    chosen = projector if variant == "physics" else kuramoto_projector(projector, seed)
                    order = kuramoto_order(seed, len(centers))
                    network = kuramoto_model(seed, chosen)
                    path = (ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_KURAMOTO_V1"
                            / variant / str(seed) / "checkpoint.pt")
                else:
                    chosen = projector if variant == "physics" else generic_projector(projector, system, seed)
                    order = target_order(system, seed, len(centers))
                    network = make_model(system, seed, arrays, chosen)
                    path = (ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_V1"
                            / system / variant / str(seed) / "checkpoint.pt")
                network.load_state_dict(torch.load(path, map_location="cpu",
                                                   weights_only=False)["state_dict"])
                network.to(device).float().eval()
                training_rho = rho_target if variant == "physics" else rho_target[order]
                training_pi = pi_target if variant == "physics" else pi_target[order]
                with torch.no_grad():
                    aux_rho, aux_pi = [], []
                    for chunk in torch.split(x_centers, 256):
                        _, aux = network(chunk, return_aux=True)
                        aux_rho.append(aux["rho"].cpu().numpy())
                        aux_pi.append(aux["pi"].cpu().numpy())
                    enhanced = network(x_val)
                    base = network.backbone(x_val)
                predicted_rho = np.concatenate(aux_rho)
                predicted_pi = np.concatenate(aux_pi)
                rho_mse = float(np.mean((predicted_rho - training_rho) ** 2))
                pi_hellinger = float(.5 * np.mean(np.sum(
                    (np.sqrt(np.clip(predicted_pi, 0, 1))
                     - np.sqrt(np.clip(training_pi, 0, 1))) ** 2, axis=1)))
                delta = enhanced - base
                delta_rms = float(delta.square().mean().sqrt().cpu())
                base_rms = float(base.square().mean().sqrt().cpu())
                network.zero_grad(set_to_none=True)
                network(x_val).square().mean().backward()
                head_gradients = {
                    name: float(getattr(network.modulator, name).weight.grad.norm().cpu())
                    for name in ("rho_head", "pi_head", "beta_head")}
                if any(value <= 0 for value in head_gradients.values()):
                    raise ValueError(f"inactive operator-level prediction head: {system}/{variant}/{seed}")
                rows.append({"system": system, "variant": variant, "seed": seed,
                             "train_center_rho_mse": rho_mse,
                             "train_center_pi_hellinger": pi_hellinger,
                             "validation_output_delta_rms": delta_rms,
                             "validation_relative_output_delta_rms": delta_rms / (base_rms + 1e-12),
                             "layer_gate_tanh": network.modulator.gates.detach().tanh().cpu().numpy().tolist(),
                             "prediction_head_gradient_norms": head_gradients,
                             "checkpoint_sha256": sha(path)})
    report = {"status": "PASS_E06_SAME_BACKBONE_TRAIN_VALIDATION_MECHANISM_AUDIT",
              "rows": rows, "jobs": len(rows),
              "train_only_geometry_targets": True,
              "test_or_holdout_inputs_used": False,
              "geometry_gate_certified": False,
              "scope": "Measures train-center descriptor fit, validation output change and active prediction gradients from frozen selected operator plug-in checkpoints. It does not choose a checkpoint or make a test performance claim."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = audit(args.out.resolve(), device=args.device)
    print(json.dumps({"status": report["status"], "jobs": report["jobs"]}, indent=2))


if __name__ == "__main__":
    main()
